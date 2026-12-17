#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

typedef NS_ENUM(NSInteger, IrodoriMode) {
    IrodoriModeStandard = 0,
    IrodoriModeHigh = 1,
};

@interface IrodoriEngine : NSObject

/// Opens PDD2 with the W8A16 w384 decoder from a local model directory.
- (nullable instancetype)initWithDirectoryURL:(NSURL *)directoryURL
                                       error:(NSError **)error
    NS_SWIFT_NAME(init(directoryURL:));

/// Standard uses PDD2 and w384. High uses v5-mf and w768. Both decoders are W8A16.
- (nullable instancetype)initWithDirectoryURL:(NSURL *)directoryURL
                                        mode:(IrodoriMode)mode
                                       error:(NSError **)error
    NS_SWIFT_NAME(init(directoryURL:mode:)) NS_DESIGNATED_INITIALIZER;

- (nullable instancetype)initWithModelURL:(NSURL *)modelURL
                               bundleURL:(NSURL *)bundleURL
                                   error:(NSError **)error
    NS_SWIFT_NAME(init(modelURL:bundleURL:));

/// Supply a local 24 kHz decoder (w384 for PDD2, w384 or w768 for v5-mf), or nil for the model default.
- (nullable instancetype)initWithModelURL:(NSURL *)modelURL
                               bundleURL:(NSURL *)bundleURL
                              decoderURL:(nullable NSURL *)decoderURL
                                   error:(NSError **)error
    NS_SWIFT_NAME(init(modelURL:bundleURL:decoderURL:)) NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

+ (BOOL)makeVoiceWithModelURL:(NSURL *)modelURL
                referenceURL:(NSURL *)referenceURL
              destinationURL:(NSURL *)destinationURL
                       error:(NSError **)error
    NS_SWIFT_NAME(makeVoice(modelURL:referenceURL:destinationURL:));

@property(nonatomic, readonly) NSInteger sampleRate;

/// Loads existing v4 DiT functions on the caller's thread. Safe alongside synthesis.
/// Checks for cancellation between functions. Already loaded functions remain usable.
- (BOOL)preloadWithMaxBranches:(NSInteger)maxBranches
                 shouldCancel:(BOOL (NS_NOESCAPE ^)(void))shouldCancel
                        error:(NSError **)error
    NS_SWIFT_NAME(preload(maxBranches:shouldCancel:));

/// Returns mono PCM samples as native float32 values. Calls on one engine serialize.
- (nullable NSData *)synthesizeText:(NSString *)text
                          voiceURL:(nullable NSURL *)voiceURL
                           caption:(nullable NSString *)caption
                      instructions:(nullable NSString *)instructions
                              seed:(uint64_t)seed
                             error:(NSError **)error
    NS_SWIFT_NAME(synthesize(text:voiceURL:caption:instructions:seed:));

/// Delivers owned mono Float32 PCM blocks at sampleRate on the caller's thread.
/// Do not wait for synthesis on this engine from either callback. Cancellation reports
/// NSUserCancelledError and the blocks already delivered may form a partial utterance.
- (BOOL)streamText:(NSString *)text
          voiceURL:(nullable NSURL *)voiceURL
           caption:(nullable NSString *)caption
      instructions:(nullable NSString *)instructions
              seed:(uint64_t)seed
      shouldCancel:(BOOL (NS_NOESCAPE ^)(void))shouldCancel
           receive:(void (NS_NOESCAPE ^)(NSData *pcm))receive
             error:(NSError **)error
    NS_SWIFT_NAME(stream(text:voiceURL:caption:instructions:seed:shouldCancel:receive:));

/// A step count of zero uses the model's default for this call.
- (BOOL)streamText:(NSString *)text
          voiceURL:(nullable NSURL *)voiceURL
           caption:(nullable NSString *)caption
      instructions:(nullable NSString *)instructions
              seed:(uint64_t)seed
             steps:(NSInteger)steps
      shouldCancel:(BOOL (NS_NOESCAPE ^)(void))shouldCancel
           receive:(void (NS_NOESCAPE ^)(NSData *pcm))receive
             error:(NSError **)error
    NS_SWIFT_NAME(stream(text:voiceURL:caption:instructions:seed:steps:shouldCancel:receive:));

@end

NS_ASSUME_NONNULL_END
