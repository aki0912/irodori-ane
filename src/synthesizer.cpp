// Modified for irodori-ane. See NOTICE.
#include "synthesizer.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "error.h"
#include "text-normalizer.h"

namespace irodori {

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/** find_flattening_point(): the first frame from which the window is flat, or the number of frames when none is. */
int flattening_point(const TailCut & cut, const std::vector<float> & x, int frames, int latent_dim) {
    for (int i = 0; i < frames; i++) {
        double sum = 0, squares = 0;
        for (int f = i; f < i + cut.window; f++) {
            for (int d = 0; d < latent_dim; d++) {
                const double v = f < frames ? x[(size_t) f * latent_dim + d] : 0.0;
                sum += v;
                squares += v * v;
            }
        }
        const double count = (double) cut.window * latent_dim, mean = sum / count;
        const double deviation = std::sqrt(std::max(0.0, squares / count - mean * mean));
        if (deviation < cut.std_threshold && std::fabs(mean) < cut.mean_threshold) return i;
    }
    return frames;
}

}  // namespace

Synthesizer::Synthesizer(const Gguf & model, const Kernels & kernels, Ane * ane)
    : m_(model), text_(model, kernels), speaker_(model, kernels), duration_(model, kernels, ane && ane->distilled()), dit_(model, kernels, ane), sampler_(dit_, model),
      codec_(model, kernels, ane) {
    latent_dim_ = (int) m_.u64("irodori-tts.latent_dim");
    tail_.window = (int) m_.u64("irodori-tts.tail.window");
    tail_.std_threshold = (float) m_.f64("irodori-tts.tail.std_threshold");
    tail_.mean_threshold = (float) m_.f64("irodori-tts.tail.mean_threshold");
    tags_ = m_.boolean("irodori-tts.text.tags");
    if (has_caption()) {
        caption_prefix_ = m_.str("irodori-tts.caption.prefix");
        caption_max_tokens_ = (int64_t) m_.u64("irodori-tts.caption.max_tokens");
    }
    if (has_style()) {
        style_prefix_ = m_.str("irodori-tts.style.prefix");
        style_max_tokens_ = (int64_t) m_.u64("irodori-tts.style.max_tokens");
    }
    if (!m_.boolean("irodori-tts.duration.null_speaker")) throw std::runtime_error("the model has no null speaker, which the voice none speaks with");
    m_.release();
}

Voice Synthesizer::voice_from_latent(const std::vector<float> & latent) const {
    Voice v;
    v.speaker = speaker_.encode(latent);
    v.tokens = (int64_t) v.speaker.size() / speaker_.dim();
    return v;
}

Voice Synthesizer::load_voice(const std::string & path) {
    const Gguf file(path);
    if (file.str("irodori-tts-voice.codec_sha256") != m_.str("irodori-tts.codec.sha256")) {
        throw std::runtime_error(path + " was made with another codec than the model's");
    }
    if (file.str("irodori-tts-voice.source") == "embedding") {
        const Tensor & t = file.tensor("speaker");
        if (t.ne[0] != speaker_.dim()) throw std::runtime_error(path + "'s speaker condition does not fit the model");
        Voice v;
        v.speaker.assign(t.f32(), t.f32() + t.elements());
        v.tokens = t.ne[1];
        return v;
    }
    const Tensor & t = file.tensor("latent");
    if (t.ne[0] != latent_dim_) throw std::runtime_error(path + "'s latent does not fit the model");
    // The file may have been replaced between segments at the same path.
    const float * data = t.f32();
    const size_t count = (size_t) t.elements();
    if (!count || last_voice_.latent.size() != count ||
        std::memcmp(data, last_voice_.latent.data(), count * sizeof(float)) != 0) {
        std::vector<float> latent(data, data + count);
        Voice voice = voice_from_latent(latent);
        last_voice_ = {std::move(latent), std::move(voice)};
    }
    return last_voice_.voice;
}

Synthesizer::Result Synthesizer::synthesize(const Request & r, const Voice & voice, const Codec::Sink & sink,
                                             const std::function<void()> & checkpoint) {
    // The request's settings, checked as speech.cpp's Synthesizer::check() checks them, before any work.
    const bool reference = voice.tokens > 0;
    if (r.guidance && !guided()) throw std::logic_error("this distilled model takes no guidance");
    if (dit_.pdd_steps() && r.steps && r.steps != dit_.pdd_steps())
        throw RequestError("invalid_argument", "PDD requires " + std::to_string(dit_.pdd_steps()) + " steps", "steps");
    const std::string caption = has_caption() ? caption_text(r.caption, caption_prefix_) : "";
    if (caption.empty() && !caption_text(r.caption, "").empty()) {
        throw RequestError("unsupported", "this model was not trained with voice captions; choose the voice with a reference, or leave out voice_caption",
                           "voice_caption");
    }
    if (!caption.empty() && reference) {
        throw RequestError("invalid_argument", "a voice caption describes the voice of a request without a reference; give voice none or leave out voice_caption",
                           "voice_caption");
    }
    const std::string style = has_style() ? caption_text(r.style, style_prefix_) : "";
    const TailCut tail = r.tail ? *r.tail : tail_;
    if (tail.keep) {
        const char * idle = tail.window != tail_.window                 ? "tail_window_size"
                            : tail.std_threshold != tail_.std_threshold   ? "tail_std_threshold"
                            : tail.mean_threshold != tail_.mean_threshold ? "tail_mean_threshold"
                                                                          : nullptr;
        if (idle) throw RequestError("invalid_argument", std::string("keep_tail leaves the tail uncut, so ") + idle + " has no effect; leave out one of them", idle);
    }
    const int steps = r.steps > 0 ? r.steps : sampler_.default_steps();
    duration_.check(r.length);
    const std::string normalized = normalize_text(r.text);
    if (normalized.empty()) throw RequestError("invalid_argument", "the text is empty after normalization; give a text to speak", "text");
    const std::optional<std::string> untagged = guided() && tags_ ? strip_tags(normalized) : std::nullopt;
    const Guidance guidance = !guided() ? Guidance{} : sampler_.check(r.guidance ? *r.guidance : sampler_.guidance(), steps,
                                                                       {reference, !caption.empty(), !style.empty(), untagged.has_value()});

    Result out;
    auto t0 = std::chrono::steady_clock::now();
    std::optional<StageScope> scope(std::in_place, out.stages, Stage::Text);
    const std::vector<int32_t> ids = text_.ids(normalized, text_.max_tokens(), "the text");
    out.tokens = (int64_t) ids.size();
    Conditions c;
    c.text = text_.encode(ids);
    c.text_tokens = out.tokens;
    if (untagged && Sampler::tags_guided(guidance)) {
        // The text without its tags, for the branch of the guidance that leaves them out.
        const std::vector<int32_t> u = text_.ids(*untagged, text_.max_tokens(), "the text without its tags");
        c.untagged = text_.encode(u);
        c.untagged_tokens = (int64_t) u.size();
    }
    // A caption is tokenized as it is written, after <s>, as the runtime's caption tokenizer takes it.
    if (!caption.empty()) {
        const std::vector<int32_t> ids_c = text_.ids(caption, caption_max_tokens_, "the voice caption");
        if (last_caption_.ids != ids_c)
            last_caption_ = {ids_c, text_.encode(ids_c, Condition::Caption)};
        c.caption = last_caption_.features;
        c.caption_tokens = (int64_t) ids_c.size();
    }
    if (!style.empty()) {
        const std::vector<int32_t> ids_s = text_.ids(style, style_max_tokens_, "the style caption");
        if (last_style_.ids != ids_s)
            last_style_ = {ids_s, text_.encode(ids_s, Condition::Style)};
        c.style = last_style_.features;
        c.style_tokens = (int64_t) ids_s.size();
    }
    c.speaker = voice.speaker;
    c.speaker_tokens = voice.tokens;
    float predicted = 0;
    scope.emplace(out.stages, Stage::Duration);
    if (!r.length.fixed()) {
        // The speaker's summary is its condition's first row, or the learned null speaker without a reference.
        predicted = Duration::sum(duration_.token_frames(ids, c.text, reference ? voice.speaker.data() : nullptr, c.caption, c.style));
    }
    const Length length = duration_.length(r.length, predicted);
    out.frames = length.frames;

    scope.emplace(out.stages, Stage::Prepare);
    const size_t n = (size_t) length.frames * latent_dim_, m = guidance.speaker_noise ? voice.speaker.size() : 0;
    std::vector<float> x = r.noise, draw = r.speaker_draw;
    if (x.empty()) {
        // The runtime draws the speaker's noise after the latent's from the same generator.
        x = gaussian_noise(r.seed, n + m);
        draw.assign(x.begin() + (std::ptrdiff_t) n, x.end());
        x.resize(n);
    }
    if (x.size() != n || draw.size() != m) throw std::runtime_error("the noise given does not have the length's frames, or its speaker noise the voice's size");
    if (guidance.speaker_noise) c.speaker_noise = speaker_noise(draw, voice.speaker);
    const Dit::Prepared prepared = dit_.prepare(c);
    out.text_seconds = seconds_since(t0);

    t0 = std::chrono::steady_clock::now();
    scope.emplace(out.stages, Stage::Sampling);
    x = sampler_.sample(prepared, std::move(x), length.frames, steps, guidance, c.untagged_tokens > 0, checkpoint);
    if (checkpoint) checkpoint();
    out.sampling_seconds = seconds_since(t0);

    int64_t samples = length.samples;
    if (!tail.keep) {
        const int flat = flattening_point(tail, x, length.frames, latent_dim_);
        if (flat > 0) samples = std::min(samples, (int64_t) flat * codec_.hop());
    }
    t0 = std::chrono::steady_clock::now();
    scope.emplace(out.stages, Stage::Codec);
    // The samples before the cut depend on no frame beyond the codec's reach past it, so the rest is not decoded.
    const int decoded = std::min(length.frames, (int) ((samples + codec_.hop() - 1) / codec_.hop()) + codec_.reach());
    x.resize((size_t) decoded * latent_dim_);
    if (sink) {
        int64_t remaining = samples;
        codec_.decode(x, nullptr, [&](const float * data, int64_t count) {
            count = std::min(count, remaining);
            if (count) sink(data, count);
            remaining -= count;
        });
        if (remaining) throw std::logic_error("decoder returned too few samples");
    } else {
        out.samples = codec_.decode(x);
        out.samples.resize((size_t) samples);
    }
    out.codec_seconds = seconds_since(t0);
    scope.reset();
    return out;
}

}  // namespace irodori
