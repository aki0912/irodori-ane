#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface IrodoriEngine : NSObject

- (nullable instancetype)initWithModelURL:(NSURL *)modelURL
                               bundleURL:(NSURL *)bundleURL
                                   error:(NSError **)error
    NS_SWIFT_NAME(init(modelURL:bundleURL:)) NS_DESIGNATED_INITIALIZER;

- (instancetype)init NS_UNAVAILABLE;
+ (instancetype)new NS_UNAVAILABLE;

@property(nonatomic, readonly) NSInteger sampleRate;

/// Returns mono PCM samples as native float32 values. Calls on one engine serialize.
- (nullable NSData *)synthesizeText:(NSString *)text
                          voiceURL:(nullable NSURL *)voiceURL
                           caption:(nullable NSString *)caption
                      instructions:(nullable NSString *)instructions
                              seed:(uint64_t)seed
                             error:(NSError **)error
    NS_SWIFT_NAME(synthesize(text:voiceURL:caption:instructions:seed:));

@end

NS_ASSUME_NONNULL_END
