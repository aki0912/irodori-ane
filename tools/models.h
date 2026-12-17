// Modified for irodori-ane. See NOTICE.
#pragma once

#include "mode.h"
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace irodori {

struct CatalogFile {
    std::string type, file;
    uint64_t size;
    std::string sha256;
};

struct CatalogModel {
    std::string name, repository, revision, type;
    std::vector<CatalogFile> files;
};

const std::vector<CatalogModel> & catalog();

Mode parse_mode(const std::string & value);
const char * mode_name(Mode mode);
std::filesystem::path mode_root(Mode mode);
std::filesystem::path decoder_path_for(Mode mode, const std::filesystem::path & root);
bool mode_ready(Mode mode, const std::filesystem::path & root);

// A model file's path: `argument` itself when it names a .gguf file, or the file of a catalog name NAME[:TYPE],
// fetched first unless it is in the model folder.
std::string model_file(const std::string & argument, bool require_ane = false);
std::filesystem::path fetch_file(const std::filesystem::path & path, const CatalogFile & file, const std::string & url);

// Fetches NAME[:TYPE] unless it is in the model folder, and returns its path.
std::filesystem::path pull(const std::string & name);

// Shared speech.cpp cache for explicit SPEECH_MODEL_DIR or alternate precision downloads.
std::filesystem::path model_dir();

}  // namespace irodori
