#pragma once

#include <filesystem>

namespace irodori {
std::filesystem::path setup_dir();
int setup_command(int argc, char ** argv);
}
