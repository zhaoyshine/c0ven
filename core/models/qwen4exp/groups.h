// Forward shared Qwen-family group planning into engine::qwen4exp.
#pragma once

#include "models/shared/qwen-family/groups.h"

namespace engine::qwen4exp {

using qwen_family::checkpoint_layout_of;
using qwen_family::default_group_widths;
using qwen_family::Group;
using qwen_family::page_classes_of;
using qwen_family::parse_group_widths;
using qwen_family::plan_groups;

}  // namespace engine::qwen4exp
