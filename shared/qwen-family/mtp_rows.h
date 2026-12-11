#ifndef QWEN_FAMILY_MTP_ROWS_H
#define QWEN_FAMILY_MTP_ROWS_H

#include "step.h"

// MTP's source row for each of the step's 16 rows, stored in StepPlan::pad and pad2[0].
SHARED_FN u64 q_mtp_pack_row(u32 row, u32 source) { return (u64)source << (4 * row); }
SHARED_FN u32 q_mtp_source(u32 low, u32 high, u32 row) { return ((row < 8 ? low : high) >> (4 * (row % 8))) & 15; }
SHARED_ASSERT(STEP_MAX_ROWS <= 16, "the MTP row map holds 16 rows");

#endif
