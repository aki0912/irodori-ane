#import "include/IrodoriANE.h"

#include "ane.h"
#include "mode.h"
#include "synthesizer.h"
#include "voice-file.h"

#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace {

std::string file_path(NSURL * url) {
    if (!url.isFileURL || !url.path.UTF8String) throw std::invalid_argument("expected a local file URL");
    return url.path.UTF8String;
}

void report_error(NSError ** error, const char * message) {
    if (!error) return;
    NSString * description = [NSString stringWithUTF8String:message] ?: @"Irodori synthesis failed";
    *error = [NSError errorWithDomain:@"IrodoriANE" code:1 userInfo:@{NSLocalizedDescriptionKey: description}];
}

struct Cancelled {};

struct Engine {
    irodori::Gguf model;
    irodori::Kernels kernels;
    irodori::Ane ane;
    irodori::Synthesizer synthesizer;
    std::recursive_mutex mutex;
    bool running = false;

    Engine(NSURL * modelURL, NSURL * bundleURL, NSURL * decoderURL, int modeWidth = 0)
        : model(file_path(modelURL)), kernels(irodori::select_kernels(irodori::Precision::F32)),
          ane(model, file_path(bundleURL), decoderURL ? file_path(decoderURL) : "", modeWidth),
          synthesizer(model, kernels, &ane) {}

    NSData * run(NSString * text, NSURL * voiceURL, NSString * caption, NSString * instructions, uint64_t seed, NSInteger steps,
                 BOOL (^shouldCancel)(void), void (^receive)(NSData *), NSError ** error) {
        try {
            std::lock_guard<std::recursive_mutex> lock(mutex);
            if (running) throw std::logic_error("cannot synthesize recursively on the same engine");
            running = true;
            struct Reset {
                bool & flag;
                ~Reset() { flag = false; }
            } reset{running};

            if (steps < 0 || steps > std::numeric_limits<int>::max())
                throw std::invalid_argument("steps must be zero for the model default or a positive 32-bit integer");
            auto checkpoint = [&] {
                if (shouldCancel && shouldCancel()) throw Cancelled{};
            };
            checkpoint();
            irodori::Request request;
            if (!text.UTF8String) throw std::invalid_argument("text is not valid UTF-8");
            request.text = text.UTF8String;
            request.caption = caption.UTF8String ?: "";
            request.style = instructions.UTF8String ?: "";
            request.seed = seed;
            request.steps = static_cast<int>(steps);
            const auto voice = voiceURL ? synthesizer.load_voice(file_path(voiceURL)) : irodori::Voice{};
            if (receive) {
                synthesizer.synthesize(request, voice, [&](const float * samples, int64_t count) {
                    checkpoint();
                    @autoreleasepool {
                        receive([NSData dataWithBytes:samples length:count * sizeof(float)]);
                    }
                    checkpoint();
                }, checkpoint);
                return [NSData data];
            }
            const auto result = synthesizer.synthesize(request, voice);
            return [NSData dataWithBytes:result.samples.data() length:result.samples.size() * sizeof(float)];
        } catch (const Cancelled &) {
            if (error) *error = [NSError errorWithDomain:NSCocoaErrorDomain code:NSUserCancelledError userInfo:nil];
        } catch (const std::exception & exception) {
            report_error(error, exception.what());
        } catch (...) {
            report_error(error, "Irodori synthesis failed");
        }
        return nil;
    }
};

}

@implementation IrodoriEngine {
    std::unique_ptr<Engine> _engine;
}

- (nullable instancetype)initWithDirectoryURL:(NSURL *)directoryURL error:(NSError **)error {
    return [self initWithDirectoryURL:directoryURL mode:IrodoriModeStandard error:error];
}

- (nullable instancetype)initWithDirectoryURL:(NSURL *)directoryURL mode:(IrodoriMode)mode
                                       error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    try {
        file_path(directoryURL);
        irodori::Mode selected;
        switch (mode) {
            case IrodoriModeStandard: selected = irodori::Mode::Standard; break;
            case IrodoriModeHigh: selected = irodori::Mode::High; break;
            default: throw std::invalid_argument("expected standard or high mode");
        }
        NSString *model = @(irodori::mode_model(selected));
        NSURL *modelURL = [directoryURL URLByAppendingPathComponent:[model stringByAppendingString:@".gguf"]];
        NSURL *bundleURL = [directoryURL URLByAppendingPathComponent:[model stringByAppendingString:@".ane"]];
        NSURL *decoderURL = [directoryURL URLByAppendingPathComponent:@(irodori::mode_decoder(selected))];
        _engine = std::make_unique<Engine>(modelURL, bundleURL, decoderURL,
                                          irodori::mode_width(selected));
    } catch (const std::exception & exception) {
        report_error(error, exception.what());
        return nil;
    } catch (...) {
        report_error(error, "Irodori model initialization failed");
        return nil;
    }
    return self;
}

- (nullable instancetype)initWithModelURL:(NSURL *)modelURL bundleURL:(NSURL *)bundleURL error:(NSError **)error {
    return [self initWithModelURL:modelURL bundleURL:bundleURL decoderURL:nil error:error];
}

- (nullable instancetype)initWithModelURL:(NSURL *)modelURL bundleURL:(NSURL *)bundleURL
                              decoderURL:(NSURL *)decoderURL error:(NSError **)error {
    self = [super init];
    if (!self) return nil;
    try {
        _engine = std::make_unique<Engine>(modelURL, bundleURL, decoderURL);
    } catch (const std::exception & exception) {
        report_error(error, exception.what());
        return nil;
    } catch (...) {
        report_error(error, "Irodori model initialization failed");
        return nil;
    }
    return self;
}

- (NSInteger)sampleRate {
    return _engine->synthesizer.sample_rate();
}

- (BOOL)preloadWithMaxBranches:(NSInteger)maxBranches
                 shouldCancel:(BOOL (NS_NOESCAPE ^)(void))shouldCancel
                        error:(NSError **)error {
    try {
        if (maxBranches < 1 || maxBranches > 4) throw std::invalid_argument("expected 1 to 4 branches");
        _engine->ane.preload_dit(static_cast<int>(maxBranches), [&] { return shouldCancel(); });
        return YES;
    } catch (const std::exception & exception) {
        report_error(error, exception.what());
    } catch (...) {
        report_error(error, "Irodori preloading failed");
    }
    return NO;
}

+ (BOOL)makeVoiceWithModelURL:(NSURL *)modelURL
                referenceURL:(NSURL *)referenceURL
              destinationURL:(NSURL *)destinationURL
                       error:(NSError **)error {
    NSURL * temporaryURL = nil;
    try {
        const auto modelPath = file_path(modelURL);
        const auto referencePath = file_path(referenceURL);
        file_path(destinationURL);
        const irodori::Gguf model(modelPath);
        const auto kernels = irodori::select_kernels(irodori::Precision::F32);
        const irodori::VoiceRecipe recipe{{referencePath}, irodori::model_lufs(model)};
        temporaryURL = [[destinationURL URLByDeletingLastPathComponent]
            URLByAppendingPathComponent:[NSUUID.UUID.UUIDString stringByAppendingPathExtension:@"voice.gguf"]];
        irodori::make_voice_file(model, kernels, recipe, file_path(temporaryURL));
        if ([NSFileManager.defaultManager moveItemAtURL:temporaryURL toURL:destinationURL error:error]) return YES;
    } catch (const std::exception & exception) {
        report_error(error, exception.what());
    } catch (...) {
        report_error(error, "Irodori voice creation failed");
    }
    if (temporaryURL) [NSFileManager.defaultManager removeItemAtURL:temporaryURL error:nullptr];
    return NO;
}

- (nullable NSData *)synthesizeText:(NSString *)text
                          voiceURL:(nullable NSURL *)voiceURL
                           caption:(nullable NSString *)caption
                      instructions:(nullable NSString *)instructions
                              seed:(uint64_t)seed
                             error:(NSError **)error {
    return _engine->run(text, voiceURL, caption, instructions, seed, 0, nil, nil, error);
}

- (BOOL)streamText:(NSString *)text
          voiceURL:(nullable NSURL *)voiceURL
           caption:(nullable NSString *)caption
      instructions:(nullable NSString *)instructions
              seed:(uint64_t)seed
      shouldCancel:(BOOL (NS_NOESCAPE ^)(void))shouldCancel
           receive:(void (NS_NOESCAPE ^)(NSData *))receive
             error:(NSError **)error {
    return [self streamText:text voiceURL:voiceURL caption:caption instructions:instructions seed:seed steps:0
              shouldCancel:shouldCancel receive:receive error:error];
}

- (BOOL)streamText:(NSString *)text
          voiceURL:(nullable NSURL *)voiceURL
           caption:(nullable NSString *)caption
      instructions:(nullable NSString *)instructions
              seed:(uint64_t)seed
             steps:(NSInteger)steps
      shouldCancel:(BOOL (NS_NOESCAPE ^)(void))shouldCancel
           receive:(void (NS_NOESCAPE ^)(NSData *))receive
             error:(NSError **)error {
    return _engine->run(text, voiceURL, caption, instructions, seed, steps, shouldCancel, receive, error) != nil;
}

@end
