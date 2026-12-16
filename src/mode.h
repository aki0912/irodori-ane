#pragma once

namespace irodori {
enum class Mode { Standard, High };

constexpr const char * mode_model(Mode mode) { return mode == Mode::High ? "mf" : "pdd2"; }
constexpr int mode_width(Mode mode) { return mode == Mode::High ? 768 : 384; }
constexpr const char * mode_decoder(Mode mode) {
    return mode == Mode::High ? "w768-24k-w8a16.ane" : "w384-24k-w8a16.ane";
}
} // namespace irodori
