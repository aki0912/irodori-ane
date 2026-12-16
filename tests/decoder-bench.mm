// Same per-process streaming benchmark for a Mac and an iOS device.
#import <Foundation/Foundation.h>
#import <mach/mach.h>
#include "synthesizer.h"
#include "wav.h"
#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace {
using namespace irodori;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

NSDictionary *footprint() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t size = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &size) != KERN_SUCCESS ||
        size < TASK_VM_INFO_REV3_COUNT) throw std::runtime_error("task_vm_info failed");
    return @{@"bytes": @(info.phys_footprint), @"peak_bytes": @(info.ledger_phys_footprint_peak),
             @"resident_bytes": @(info.resident_size)};
}

void generate(Synthesizer &engine, const Voice &voice, const Request &req, const fs::path &file,
              NSString *speaker, int runs, NSMutableArray *rows) {
    for (int i = 0; i <= runs; ++i) {
        @autoreleasepool {
            std::vector<float> audio;
            double first = -1;
            auto thermal = NSProcessInfo.processInfo.thermalState;
            const auto start = Clock::now();
            auto result = engine.synthesize(req, voice, [&](const float *x, int64_t n) {
                if (first < 0) first = elapsed(start);
                audio.insert(audio.end(), x, x + n);
            });
            const double seconds = elapsed(start);
            NSDictionary *memory = footprint();
            double power = 0, peak = 0;
            size_t clipped = 0;
            for (float v : audio) {
                power += v * v;
                peak = std::max(peak, std::abs(double(v)));
                if (std::abs(v) >= 1) ++clipped;
            }
            if (first < 0 || !std::isfinite(power) || power < 1e-6) throw std::runtime_error("invalid PCM");
            if (i > 0) {
                [rows addObject:@{@"speaker":speaker, @"iteration":@(i), @"seconds":@(seconds),
                    @"first":@(first), @"codec":@(result.codec_seconds), @"sampling":@(result.sampling_seconds),
                    @"memory":memory, @"frames":@(result.frames), @"samples":@(audio.size()),
                    @"peak":@(peak), @"clipped":@(clipped), @"thermal_before":@(thermal),
                    @"thermal_after":@(NSProcessInfo.processInfo.thermalState)}];
            }
            if (i == runs) write_wav(file.string(), audio, engine.sample_rate());
        }
    }
}
} // namespace

void decoder_bench(NSString *profile, NSString *gguf, NSString *core, NSString *decoders,
                   NSString *voices, NSString *output) {
    NSDictionary *bundles = @{@"mf":@"", @"v5":@"", @"pdd2":@"w384-24k.ane", @"pdd4":@"",
                              @"pdd2int":@"w384-24k-w8a16.ane",
                              @"384fp":@"w384-24k.ane", @"384int":@"w384-24k-w8a16.ane",
                              @"768fp":@"w768-24k.ane", @"768int":@"w768-24k-w8a16.ane"};
    NSString *bundle = bundles[profile];
    if (!bundle) throw std::runtime_error("unknown decoder profile");
    fs::path out(output.fileSystemRepresentation);
    fs::create_directories(out);
    std::string decoder;
    if (bundle.length) decoder = [decoders stringByAppendingPathComponent:bundle].fileSystemRepresentation;
    const auto start = Clock::now();
    Gguf model(gguf.fileSystemRepresentation);
    auto kernels = select_kernels(Precision::F32);
    Ane ane(model, core.fileSystemRepresentation, decoder);
    Synthesizer engine(model, kernels, &ane);
    int pdd = [profile hasPrefix:@"pdd2"] ? 2 : [profile isEqual:@"pdd4"] ? 4 : 0;
    bool v5 = [profile isEqual:@"v5"];
    if (engine.meanflow() != (!pdd && !v5) || model.pdd_steps() != pdd ||
        engine.default_steps() != (v5 ? 40 : pdd ? pdd : 4) || engine.sample_rate() != (bundle.length || pdd ? 24000 : 48000) ||
        ((bundle.length || pdd) && ane.decoder_int8_weights() != bool([profile hasSuffix:@"int"])))
        throw std::runtime_error("wrong decoder or synthesis model");
    const double load = elapsed(start);
    NSMutableArray *rows = [NSMutableArray array];
    NSDictionary *initial = footprint();
    NSDictionary *texts = @{@"standard":@"おはようございます。今日はいい天気ですね。",
        @"hiss":@"静かな図書室で、白いシャツの袖をそっと直した。",
        @"long":@"電車が到着するまで、あと少し時間があります。窓の外には、雪をかぶった山が見えました。"};
    for (NSString *speaker in @[@"none", @"s1", @"s2", @"s3"]) {
        Voice voice;
        if (![speaker isEqual:@"none"]) {
            NSString *name = [speaker stringByAppendingString:@".voice.gguf"];
            voice = engine.load_voice([voices stringByAppendingPathComponent:name].fileSystemRepresentation);
            if (voice.speaker.empty()) throw std::runtime_error("empty voice");
        }
        for (NSString *key in @[@"standard", @"hiss", @"long"]) {
            Request req;
            req.seed = 42;
            req.text = [texts[key] UTF8String];
            NSString *name = [NSString stringWithFormat:@"%@-%@-%@.wav", profile, speaker, key];
            int runs = [key isEqual:@"standard"] && ([speaker isEqual:@"none"] || [speaker isEqual:@"s1"]) ? 7 : 0;
            generate(engine, voice, req, out / name.fileSystemRepresentation, speaker, runs, rows);
        }
    }
    if (!ane.predictions()) throw std::runtime_error("no Core ML predictions");
    NSDictionary *report = @{@"profile":profile, @"rate":@(engine.sample_rate()), @"threads":@(threads()),
        @"decoder_int8":@(ane.decoder_int8_weights()), @"steps":@(engine.default_steps()),
        @"load_seconds":@(load), @"loaded":initial, @"final":footprint(), @"rows":rows, @"seed":@42,
        @"texts":texts, @"os":NSProcessInfo.processInfo.operatingSystemVersionString};
    NSData *data = [NSJSONSerialization dataWithJSONObject:report options:NSJSONWritingPrettyPrinted error:nil];
    if (!data || ![data writeToFile:[output stringByAppendingPathComponent:[profile stringByAppendingString:@".json"]]
                            atomically:YES]) throw std::runtime_error("cannot save decoder benchmark");
}

#if TARGET_OS_OSX
int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 7) {
            fprintf(stderr, "usage: decoder-bench PROFILE MODEL.gguf MODEL.ane DECODERS VOICES OUTPUT\n");
            return 2;
        }
        try {
            decoder_bench(@(argv[1]), @(argv[2]), @(argv[3]), @(argv[4]), @(argv[5]), @(argv[6]));
        } catch (const std::exception &e) {
            fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
#endif
