#import <UIKit/UIKit.h>
#import <mach/mach.h>
#import <sys/resource.h>
#import <sys/utsname.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "ane.h"
#include "synthesizer.h"
#include "wav.h"

#ifdef IRODORI_REFERENCE
#define irodori reference
#include "src/ane.h"
#include "src/synthesizer.h"
#undef irodori
#endif

namespace {

using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

double cpu_seconds() {
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
    return usage.ru_utime.tv_sec + usage.ru_utime.tv_usec * 1e-6 +
           usage.ru_stime.tv_sec + usage.ru_stime.tv_usec * 1e-6;
}

NSDictionary *memory() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
        return @{ @"available": @NO };
    }
    return @{ @"available": @YES, @"physical_footprint_bytes": @(info.phys_footprint),
              @"resident_bytes": @(info.resident_size), @"peak_resident_bytes": @(info.resident_size_peak) };
}

NSString *thermal() {
    switch (NSProcessInfo.processInfo.thermalState) {
        case NSProcessInfoThermalStateNominal: return @"nominal";
        case NSProcessInfoThermalStateFair: return @"fair";
        case NSProcessInfoThermalStateSerious: return @"serious";
        case NSProcessInfoThermalStateCritical: return @"critical";
    }
    return @"unknown";
}

void save(NSDictionary *report, NSURL *url) {
    NSError *error = nil;
    NSData *json = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:&error];
    if (!json || ![json writeToURL:url options:NSDataWritingAtomic error:&error]) {
        throw std::runtime_error(error.localizedDescription.UTF8String ?: "cannot save report");
    }
}

void log_json(NSDictionary *row) {
    NSData *json = [NSJSONSerialization dataWithJSONObject:row options:0 error:nullptr];
    if (json) {
        fwrite(json.bytes, 1, json.length, stdout);
        fputc('\n', stdout);
        fflush(stdout);
    }
}

NSDictionary *validate(const std::vector<float> &samples) {
    if (samples.empty()) throw std::runtime_error("synthesis returned no audio");
    double squares = 0;
    float peak = 0;
    uint64_t clipped = 0;
    for (float sample : samples) {
        if (!std::isfinite(sample)) throw std::runtime_error("synthesis returned non-finite audio");
        squares += static_cast<double>(sample) * sample;
        peak = std::max(peak, std::fabs(sample));
        clipped += std::fabs(sample) > 1;
    }
    double rms = std::sqrt(squares / samples.size());
    if (rms < 1e-6) throw std::runtime_error("synthesis returned silent audio");
    return @{ @"finite": @YES, @"rms": @(rms), @"peak": @(peak), @"clipped_samples": @(clipped) };
}

NSDictionary *summary(NSArray<NSDictionary *> *rows, NSString *backend) {
    std::vector<double> values;
    for (NSDictionary *row in rows) {
        if ([row[@"backend"] isEqual:backend] && [row[@"status"] isEqual:@"ok"]) {
            values.push_back([row[@"synthesis_seconds"] doubleValue]);
        }
    }
    if (values.empty()) return @{ @"count": @0 };
    std::sort(values.begin(), values.end());
    size_t mid = values.size() / 2;
    double median = values.size() % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
    return @{ @"count": @(values.size()), @"median_seconds": @(median),
              @"min_seconds": @(values.front()), @"max_seconds": @(values.back()) };
}

NSString *benchmark(NSArray<NSString *> *arguments, bool suite = false) {
    NSString *variant = arguments.count > 1 ? arguments[1] : @"mf";
    NSString *backend = arguments.count > 2 ? arguments[2] : @"ane";
    NSInteger repeats = 5;
    if (arguments.count > 3) {
        NSScanner *scanner = [NSScanner scannerWithString:arguments[3]];
        if (![scanner scanInteger:&repeats] || !scanner.isAtEnd) throw std::runtime_error("repeat count must be an integer");
    }
    if (![@[@"mf", @"v5", @"pdd2", @"pdd4"] containsObject:variant])
        throw std::runtime_error("model must be mf, v5, pdd2 or pdd4");
    const bool stream = [backend isEqual:@"stream"];
    bool compare = false;
#ifdef IRODORI_REFERENCE
    compare = [backend isEqual:@"compare"];
#endif
    if (!compare && !stream && !([backend isEqual:@"ane"] || [backend isEqual:@"cpu"] || [backend isEqual:@"both"])) {
        throw std::runtime_error("backend must be ane, cpu, both or stream");
    }
    if (repeats < 1 || repeats > 100) throw std::runtime_error("repeat count must be between 1 and 100");
    NSURL *documents = [NSFileManager.defaultManager URLsForDirectory:NSDocumentDirectory inDomains:NSUserDomainMask].firstObject;
    NSString *outputName = suite ? [@"suite-" stringByAppendingString:variant] : variant;
    NSString *suffix = compare ? @"-compare.json" : stream ? @"-stream.json" : @".json";
    NSURL *reportURL = [documents URLByAppendingPathComponent:[outputName stringByAppendingString:suffix]];
    NSMutableArray<NSDictionary *> *rows = [NSMutableArray array];
    NSMutableDictionary *report = [@{ @"variant": variant, @"backend": backend, @"requested_repeats": @(repeats),
        @"rows": rows, @"errors": @0, @"status": @"starting", @"warmup_runs_per_backend": @1,
        @"timed_region": @"synthesize call, excluding validation, WAV writing and model loading",
        @"comparison_verdict": @"inconclusive until output quality and execution limiter are reviewed",
        @"os": NSProcessInfo.processInfo.operatingSystemVersionString,
        @"physical_memory_bytes": @(NSProcessInfo.processInfo.physicalMemory),
        @"processor_count": @(NSProcessInfo.processInfo.processorCount),
        @"start_time": [NSISO8601DateFormatter stringFromDate:NSDate.date timeZone:NSTimeZone.localTimeZone formatOptions:NSISO8601DateFormatWithInternetDateTime] } mutableCopy];
    utsname system{};
    if (uname(&system) == 0) report[@"hardware"] = @(system.machine);
    save(report, reportURL);
    try {
        NSURL *modelDirectory = [documents URLByAppendingPathComponent:@"models" isDirectory:YES];
        NSURL *modelURL = [modelDirectory URLByAppendingPathComponent:[variant stringByAppendingString:@".gguf"]];
        if (!stream) irodori::set_threads(2);
        const irodori::Kernels kernels = irodori::select_kernels(irodori::Precision::F32);
        report[@"cpu_kernels"] = @(kernels.name);
        report[@"cpu_threads"] = @(irodori::threads());
        auto loadStart = Clock::now();
        irodori::Gguf model(modelURL.path.UTF8String);
        std::unique_ptr<irodori::Ane> ane;
        std::unique_ptr<irodori::Synthesizer> cpuEngine, aneEngine;
        NSArray<NSString *> *backends = [backend isEqual:@"both"] ? @[ @"cpu", @"ane" ] : @[ backend ];
        if (suite && ([variant isEqual:@"mf"] || [variant isEqual:@"v5"]))
            modelDirectory = [modelDirectory URLByAppendingPathComponent:@"coreml-v4.2" isDirectory:YES];
        NSURL *bundleURL = [modelDirectory URLByAppendingPathComponent:[variant stringByAppendingString:@".ane"] isDirectory:YES];
#ifdef IRODORI_REFERENCE
        std::unique_ptr<reference::Gguf> previous;
        std::unique_ptr<reference::Ane> previousANE;
        std::unique_ptr<reference::Synthesizer> previousEngine;
        auto oldKernels = reference::select_kernels(reference::Precision::F32);
        if (compare) {
            backends = @[@"old", @"new"];
            report[@"reference_commit"] = @(IRODORI_REFERENCE);
            reference::set_threads(2);
            previous = std::make_unique<reference::Gguf>(modelURL.path.UTF8String);
            previousANE = std::make_unique<reference::Ane>(*previous, bundleURL.path.UTF8String);
            previousEngine = std::make_unique<reference::Synthesizer>(*previous, oldKernels, previousANE.get());
        }
#endif
        for (NSString *name in backends) {
            if ([name isEqual:@"old"]) continue;
            if ([name isEqual:@"cpu"]) {
                cpuEngine = std::make_unique<irodori::Synthesizer>(model, kernels);
            } else {
                ane = std::make_unique<irodori::Ane>(model, std::string(bundleURL.path.UTF8String));
                aneEngine = std::make_unique<irodori::Synthesizer>(model, kernels, ane.get());
                report[@"compute_plan"] = @(ane->plan().c_str());
                report[@"tile"] = @(ane->tile());
                log_json(@{@"plan":report[@"compute_plan"]});
            }
        }
        report[@"load_seconds"] = @(seconds(loadStart));
        report[@"memory_after_loading"] = memory();
        irodori::Request request;
        request.text = "おはようございます。今日はいい天気ですね。";
        if (arguments.count > 4) request.text = arguments[4].UTF8String;
        request.seed = 42;
        report[@"text"] = @(request.text.c_str());
        report[@"seed"] = @(request.seed);
        report[@"steps"] = @(cpuEngine ? cpuEngine->default_steps() : aneEngine->default_steps());
        std::vector<float> referenceAudio;
        auto run = [&](NSString *name, auto &engine, auto *accelerator, const auto &input, NSInteger iteration) {
            if (engine.default_steps() != [report[@"steps"] intValue]) throw std::runtime_error("step mismatch");
            uint64_t before = accelerator ? accelerator->predictions() : 0;
            NSString *thermalBefore = thermal();
            NSDictionary *memoryBefore = memory();
            double cpuStart = cpu_seconds();
            double firstPCM = 0;
            int blocks = 0;
            auto start = Clock::now();
            auto result = [&] {
                if constexpr (std::is_same_v<std::decay_t<decltype(engine)>, irodori::Synthesizer>) {
                    if (stream) {
                        std::vector<float> pcm;
                        auto output = engine.synthesize(input, {}, [&](const float * data, int64_t count) {
                            if (blocks++ == 0) firstPCM = seconds(start);
                            pcm.insert(pcm.end(), data, data + count);
                        });
                        output.samples = std::move(pcm);
                        return output;
                    }
                }
                return engine.synthesize(input, {});
            }();
            double elapsed = seconds(start);
            double consumedCPU = cpu_seconds() - cpuStart;
            uint64_t predictions = accelerator ? accelerator->predictions() - before : 0;
            NSDictionary *audio = validate(result.samples);
            if (accelerator && predictions == 0) throw std::runtime_error("ANE backend made no predictions");
            if (iteration == 0) return;
            NSMutableDictionary *stages = [NSMutableDictionary dictionary];
            for (int stage = 0; stage < irodori::kStages; ++stage) {
                stages[@(irodori::kStageNames[stage])] = @{
                    @"seconds": @(result.stages.seconds[stage]), @"macs": @(result.stages.macs[stage]) };
            }
            double audioSeconds = static_cast<double>(result.samples.size()) / engine.sample_rate();
            NSMutableDictionary *row = [@{ @"status": @"ok", @"backend": name, @"iteration": @(iteration),
                @"synthesis_seconds": @(elapsed), @"process_cpu_seconds": @(consumedCPU),
                @"audio_seconds": @(audioSeconds), @"rtf": @(elapsed / audioSeconds),
                @"sample_count": @(result.samples.size()), @"sample_rate": @(engine.sample_rate()),
                @"frames": @(result.frames), @"tokens": @(result.tokens), @"predictions": @(predictions),
                @"thermal_before": thermalBefore, @"thermal_after": thermal(),
                @"memory_before": memoryBefore, @"memory_after": memory(), @"audio_validation": audio,
                @"text_seconds": @(result.text_seconds), @"sampling_seconds": @(result.sampling_seconds),
                @"codec_seconds": @(result.codec_seconds), @"stages": stages } mutableCopy];
            if (stream) {
                row[@"first_pcm_seconds"] = @(firstPCM);
                row[@"pcm_blocks"] = @(blocks);
            }
            if (backends.count == 2 && [name isEqual:backends.firstObject]) referenceAudio = result.samples;
            if (backends.count == 2 && [name isEqual:backends.lastObject]) {
                row[compare ? @"matches_old_sample_count" : @"matches_cpu_sample_count"] = @(referenceAudio.size() == result.samples.size());
                if (referenceAudio.size() == result.samples.size()) {
                    double signal = 0, noise = 0;
                    for (size_t sample = 0; sample < referenceAudio.size(); ++sample) {
                        double expected = referenceAudio[sample];
                        double difference = expected - result.samples[sample];
                        signal += expected * expected;
                        noise += difference * difference;
                    }
                    row[compare ? @"identical_to_old" : @"identical_to_cpu"] = @(noise == 0);
                    if (noise > 0) row[@"waveform_snr_db"] = @(10 * std::log10(signal / noise));
                }
            }
            NSString *filename = [NSString stringWithFormat:@"%@-%@.wav", outputName, name];
            NSURL *wavURL = [documents URLByAppendingPathComponent:filename];
            irodori::write_wav(wavURL.path.UTF8String, result.samples, engine.sample_rate());
            auto written = irodori::read_wav(wavURL.path.UTF8String);
            if (written.samples.size() != result.samples.size() || written.sample_rate != engine.sample_rate()) {
                throw std::runtime_error("written WAV does not match synthesis");
            }
            validate(written.samples);
            [rows addObject:row];
            save(report, reportURL);
            log_json(row);
        };
        report[@"status"] = @"running";
        save(report, reportURL);
        for (NSInteger iteration = 0; iteration <= repeats; ++iteration) {
            for (NSString *name in backends) {
                @autoreleasepool {
#ifdef IRODORI_REFERENCE
                    if ([name isEqual:@"old"]) {
                        reference::Request oldRequest;
                        oldRequest.text = request.text;
                        oldRequest.seed = request.seed;
                        run(name, *previousEngine, previousANE.get(), oldRequest, iteration);
                        continue;
                    }
#endif
                    if ([name isEqual:@"cpu"]) run(name, *cpuEngine, static_cast<irodori::Ane *>(nullptr), request, iteration);
                    else run(name, *aneEngine, ane.get(), request, iteration);
                }
            }
        }
        report[@"summary"] = stream ? @{ @"stream": summary(rows, @"stream") } : compare
            ? @{ @"old": summary(rows, @"old"), @"new": summary(rows, @"new") }
            : @{ @"cpu": summary(rows, @"cpu"), @"ane": summary(rows, @"ane") };
        report[@"status"] = @"complete";
        save(report, reportURL);
        log_json(@{ @"event": @"complete", @"variant": variant, @"summary": report[@"summary"] });
        return [NSString stringWithFormat:@"Completed %@. Results saved to %@.", variant, reportURL.lastPathComponent];
    } catch (const std::exception &error) {
        report[@"errors"] = @([report[@"errors"] integerValue] + 1);
        report[@"status"] = @"failed";
        report[@"error"] = @(error.what());
        save(report, reportURL);
        throw;
    }
}

}

@interface BenchmarkApp : UIResponder <UIApplicationDelegate>
@end
@implementation BenchmarkApp
@end

@interface BenchmarkScene : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow *window;
@property(nonatomic, strong) UILabel *statusLabel;
@end

@implementation BenchmarkScene

- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)options {
    UIApplication.sharedApplication.idleTimerDisabled = YES;
    self.window = [[UIWindow alloc] initWithWindowScene:(UIWindowScene *)scene];
    UIViewController *controller = [UIViewController new];
    controller.view.backgroundColor = UIColor.systemBackgroundColor;
    self.statusLabel = [UILabel new];
    self.statusLabel.numberOfLines = 0;
    self.statusLabel.textAlignment = NSTextAlignmentCenter;
    self.statusLabel.text = @"Running Irodori synthesis checks.";
    self.statusLabel.translatesAutoresizingMaskIntoConstraints = NO;
    [controller.view addSubview:self.statusLabel];
    [NSLayoutConstraint activateConstraints:@[
        [self.statusLabel.leadingAnchor constraintEqualToAnchor:controller.view.leadingAnchor constant:24],
        [self.statusLabel.trailingAnchor constraintEqualToAnchor:controller.view.trailingAnchor constant:-24],
        [self.statusLabel.centerYAnchor constraintEqualToAnchor:controller.view.centerYAnchor] ]];
    self.window.rootViewController = controller;
    [self.window makeKeyAndVisible];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        @autoreleasepool {
            NSString *message;
            try {
                NSArray<NSString *> *args = NSProcessInfo.processInfo.arguments;
                if (args.count > 1 && [args[1] isEqual:@"suite"]) {
                    for (NSString *model in @[@"pdd2", @"mf", @"pdd4", @"v5"]) {
                        @autoreleasepool {
                            benchmark(@[args[0], model, @"stream", @"5"], true);
                        }
                    }
                    message = @"Completed all four models.";
                    log_json(@{@"event": @"suite_complete"});
                } else {
                    message = benchmark(args);
                }
            } catch (const std::exception &error) {
                message = [NSString stringWithFormat:@"Failed. %s", error.what()];
                log_json(@{ @"event": @"failed", @"error": @(error.what()) });
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                self.statusLabel.text = message;
                UIApplication.sharedApplication.idleTimerDisabled = NO;
            });
        }
    });
}

@end

int main(int argc, char **argv) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass(BenchmarkApp.class));
    }
}
