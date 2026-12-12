#pragma once

#include <string>
#include <vector>

namespace irodori {

struct Finished {
    int code = -1;  // -1 when the program could not start
    std::string out;
};

// Runs a program found on PATH with stdin on /dev/null; its stdout is captured when `capture`, and otherwise goes to this
// process's stderr, since stdout belongs to what the command prints for scripts. Its stderr is shared unless `quiet`.
Finished run(const std::vector<std::string> & args, bool capture, bool quiet = false);

// Whether a program is on PATH.
bool on_path(const std::string & program);

}  // namespace irodori
