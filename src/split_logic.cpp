// split_logic.cpp
//
// This translation unit is empty on purpose. All split functions are templates
// on the response type, so their definitions live in split_logic.h, where each
// tree type can instantiate them. The file is kept so that the header has a
// matching source file and is compiled on its own at least once, which catches
// a missing include in the header.

#include "split_logic.h"
