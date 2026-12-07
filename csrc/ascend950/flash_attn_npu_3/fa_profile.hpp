/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0.
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the license.
 *
 * Modified by Minghua Shen, 2026.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <locale>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

#include <ATen/ATen.h>

#include "acl/acl.h"
#include "acl/acl_prof.h"
#include <aprof_pub.h>
#include "torch_npu/csrc/core/npu/NPUFormat.h"

// Older torch_npu builds may include their bundled ACL header before the
// CANN header. Use the documented version-1 layout in that case.
#ifndef ACL_PROF_TENSOR_INFO_DEFINED
#define ACL_PROF_TENSOR_INFO_DEFINED
#define ACL_PROF_EVENT_ATTR_VERSION 1
struct aclprofTensor {
    uint32_t type;
    uint32_t format;
    uint32_t dataType;
    uint32_t shapeDim;
    uint32_t shape[8];
};
struct aclprofTensorInfo {
    uint64_t opNameId;
    uint64_t opTypeId;
    uint32_t resv;
    uint32_t tensorNum;
    uint32_t kernelType;
    uint32_t blockNums;
    void* stream;
    aclprofTensor* tensors;
};
struct aclprofEventAttributes {
    uint16_t version;
    uint16_t size;
    uint32_t messageType;
    union Message {
        aclprofTensorInfo* tensorInfo;
    } message;
};
extern "C" {
MSVP_PROF_API uint64_t aclprofStr2Id(const char* message);
MSVP_PROF_API aclError aclprofRangePushEx(aclprofEventAttributes* attr);
MSVP_PROF_API aclError aclprofRangePop();
}
#endif

namespace fa3_profile __attribute__((visibility("hidden"))) {

constexpr unsigned kShapes = 1;
constexpr unsigned kTaskL0 = 2;
constexpr unsigned kAttributes = 4;
inline std::atomic<unsigned> mode{0};
inline std::atomic<uint64_t> sequence{0};

inline bool SampleOptionEquals(std::string_view options, std::string_view key, std::string_view expected)
{
    constexpr std::string_view whitespace = " \t\r\n";
    const auto field = options.find(key);
    if (field == std::string_view::npos) {
        return false;
    }
    const auto colon = options.find_first_not_of(whitespace, field + key.size());
    if (colon == std::string_view::npos || options[colon] != ':') {
        return false;
    }
    const auto value = options.find_first_not_of(whitespace, colon + 1);
    return value != std::string_view::npos && options.substr(value, expected.size()) == expected;
}

inline int32_t UpdateProfilingState(uint32_t control, void* data, uint32_t length)
{
    if (control != PROF_CTRL_SWITCH || data == nullptr || length != sizeof(MsprofCommandHandle)) {
        return 0;
    }

    const auto& command = *static_cast<const MsprofCommandHandle*>(data);
    switch (command.type) {
    case PROF_COMMANDHANDLE_TYPE_START: {
        const bool shapes = (command.profSwitch & PROF_TASK_TIME_MASK) != 0 &&
                            (command.profSwitch & PROF_TASK_TIME_L1_MASK) != 0;
        unsigned active = shapes ? kShapes : 0U;
        if (shapes) {
            const char* config = std::getenv("PROFILER_SAMPLECONFIG");
            const std::string_view options(config ? config : "");
            // In-process Level1 profiling can start without a sample config.
            // Use task-level reporting only for explicitly requested L0 shapes.
            if (SampleOptionEquals(options, "\"taskTime\"", "\"l0\"") &&
                SampleOptionEquals(options, "\"aicoreShape\"", "\"on\"")) {
                active |= kTaskL0;
            }
            if ((command.profSwitch & PROF_MSPROFTX_MASK) != 0 ||
                SampleOptionEquals(options, "\"msproftx\"", "\"on\"")) {
                active |= kAttributes;
            }
        }
        mode.store(active, std::memory_order_relaxed);
        break;
    }
    case PROF_COMMANDHANDLE_TYPE_STOP:
    case PROF_COMMANDHANDLE_TYPE_FINALIZE:
        mode.store(0, std::memory_order_relaxed);
        break;
    default:
        break;
    }
    return 0;
}

inline void RegisterProfilingCallback()
{
    // CANN delivers tensor-info switches through the ACLNN reporting module.
    constexpr uint32_t nnopbase_module_id = 61;
    static const int32_t status = MsprofRegisterCallback(nnopbase_module_id, UpdateProfilingState);
    (void)status;
}

inline bool IsEnabled()
{
    return (mode.load(std::memory_order_relaxed) & kShapes) != 0;
}

inline aclDataType ProfileDataType(at::ScalarType type)
{
    switch (type) {
    case at::kHalf:
        return ACL_FLOAT16;
    case at::kBFloat16:
        return ACL_BF16;
    case at::ScalarType::Float8_e4m3fn:
        return ACL_FLOAT8_E4M3FN;
#if __has_include(<c10/util/Float8_e8m0fnu.h>)
    case at::ScalarType::Float8_e8m0fnu:
        return ACL_FLOAT8_E8M0;
#endif
    case at::kFloat:
        return ACL_FLOAT;
    case at::kInt:
        return ACL_INT32;
    case at::kByte:
        return ACL_UINT8;
    default:
        return ACL_DT_UNDEFINED;
    }
}

inline const at::Tensor* TensorPtr(const std::optional<at::Tensor>& tensor)
{
    return tensor ? &*tensor : nullptr;
}

inline void WriteFloat(std::ostream& stream, float value)
{
    if (std::isfinite(value)) {
        stream.precision(std::numeric_limits<float>::max_digits10);
        stream << value;
    } else {
        stream << (std::isnan(value) ? "\"nan\"" : (value > 0 ? "\"inf\"" : "\"-inf\""));
    }
}

struct TensorArgument {
    const char* name;
    const at::Tensor* tensor;
};

class TensorInfo {
  public:
    TensorInfo() = default;

    TensorInfo(std::initializer_list<const at::Tensor*> inputs, std::initializer_list<const at::Tensor*> outputs)
    {
        if (IsEnabled()) {
            tensors_.reserve(inputs.size() + outputs.size());
            for (const auto* tensor : inputs) {
                Append(tensor, MSPROF_GE_TENSOR_TYPE_INPUT);
            }
            AppendOutputs(outputs);
        }
    }

    template <typename WriteParameters>
    TensorInfo(const char* scope, std::initializer_list<TensorArgument> inputs,
               std::initializer_list<const at::Tensor*> outputs, WriteParameters writeParameters)
    {
        const auto active = mode.load(std::memory_order_relaxed);
        if ((active & kShapes) == 0) {
            return;
        }
        scope_ = scope;
        tensors_.reserve(inputs.size() + outputs.size());
        if ((active & (kTaskL0 | kAttributes)) == 0) {
            for (const auto& input : inputs) {
                Append(input.tensor, MSPROF_GE_TENSOR_TYPE_INPUT);
            }
            AppendOutputs(outputs);
            return;
        }
        std::ostringstream fields;
        fields.imbue(std::locale::classic());
        fields << std::boolalpha << "{\"fa3_scope\":\"" << scope << "\",\"inputs\":[";
        const char* separator = "";
        for (const auto& input : inputs) {
            if (Append(input.tensor, MSPROF_GE_TENSOR_TYPE_INPUT)) {
                fields << separator << '"' << input.name << '"';
                separator = ",";
            }
        }
        fields << "],\"params\":{";
        writeParameters(fields);
        fields << "}}";
        parameters_ = fields.str();
        AppendOutputs(outputs);
    }

    class LaunchRange {
      public:
        LaunchRange(const TensorInfo& profile, aclrtStream stream, uint32_t blockDim)
            : profile_(profile)
        {
            const auto active = mode.load(std::memory_order_relaxed);
            if ((active & kShapes) == 0 || profile.tensors_.empty()) {
                return;
            }
            taskL0_ = (active & kTaskL0) != 0;
            trace_ = (active & kAttributes) != 0 && !profile.parameters_.empty();
            if (taskL0_ || trace_) {
                begin_ = MsprofSysCycleTime();
            }
            if (taskL0_) {
                return;
            }
            // Associate descriptors with the real launch on this thread and stream.
            const uint64_t id = aclprofStr2Id("Refer_to_kernelName");
            if (id == std::numeric_limits<uint64_t>::max()) {
                return;
            }
            info_.opNameId = id;
            info_.opTypeId = id;
            info_.tensorNum = static_cast<uint32_t>(profile.tensors_.size());
            info_.blockNums = blockDim;
            info_.stream = stream;
            info_.tensors = const_cast<aclprofTensor*>(profile.tensors_.data());
            attributes_.version = ACL_PROF_EVENT_ATTR_VERSION;
            attributes_.size = sizeof(attributes_.message);
            attributes_.messageType = 0; // Tensor information
            attributes_.message.tensorInfo = &info_;
            pushed_ = aclprofRangePushEx(&attributes_) == ACL_SUCCESS;
        }

        LaunchRange(const LaunchRange&) = delete;
        LaunchRange& operator=(const LaunchRange&) = delete;

        ~LaunchRange()
        {
            if (pushed_) {
                (void)aclprofRangePop();
            }
        }

        void Finish()
        {
            if (taskL0_ && begin_ != 0) {
                profile_.ReportTaskL0(begin_);
            }
            if (pushed_) {
                (void)aclprofRangePop();
                pushed_ = false;
            }
            if (trace_ && begin_ != 0) {
                profile_.ReportTraceParameters(begin_);
            }
        }

      private:
        const TensorInfo& profile_;
        aclprofTensorInfo info_{};
        aclprofEventAttributes attributes_{};
        uint64_t begin_ = 0;
        bool taskL0_ = false;
        bool trace_ = false;
        bool pushed_ = false;
    };

    template <typename Launch>
    void operator()(aclrtStream stream, uint32_t blockDim, Launch&& launch) const
    {
        if (tensors_.empty()) {
            launch();
            return;
        }
        LaunchRange range(*this, stream, blockDim);
        launch();
        range.Finish();
    }

  private:
    void ReportTaskL0(uint64_t begin) const
    {
        // Keep the task's original device kernel name in msprof.
        constexpr char kernel_name_ref[] = "Refer_to_kernelName";
        MsprofApi launch{};
        launch.endTime = MsprofSysCycleTime();
        launch.beginTime = begin;
        launch.level = MSPROF_REPORT_NODE_LEVEL;
        launch.type = MSPROF_REPORT_NODE_LAUNCH_TYPE;
        launch.threadId = static_cast<uint32_t>(syscall(SYS_gettid));
        launch.itemId = MsprofGetHashId(kernel_name_ref, sizeof(kernel_name_ref) - 1);
        if (MsprofReportApi(1, &launch) != 0) {
            return;
        }

        MsprofAdditionalInfo event{};
        event.level = launch.level;
        event.type = MSPROF_REPORT_NODE_TENSOR_INFO_TYPE;
        event.threadId = launch.threadId;
        event.timeStamp = begin + 1;
        static_assert(sizeof(MsprofTensorInfo) <= sizeof(event.data));
        event.dataLen = sizeof(MsprofTensorInfo);
        for (size_t offset = 0; offset < tensors_.size(); offset += MSPROF_GE_TENSOR_DATA_NUM) {
            MsprofTensorInfo info{};
            info.opName = launch.itemId;
            info.tensorNum = std::min<size_t>(tensors_.size() - offset, MSPROF_GE_TENSOR_DATA_NUM);
            for (uint32_t i = 0; i < info.tensorNum; ++i) {
                const auto& src = tensors_[offset + i];
                auto& dst = info.tensorData[i];
                dst.tensorType = src.type;
                dst.format = src.format;
                dst.dataType = src.dataType;
                std::copy_n(src.shape, src.shapeDim, dst.shape);
            }
            std::memcpy(event.data, &info, sizeof(info));
            (void)MsprofReportAdditionalInfo(1, &event, sizeof(event));
        }

        if (!parameters_.empty()) {
            // The hash dictionary stores the fields for this tensor record.
            MsprofCompactInfo attr{};
            attr.level = launch.level;
            attr.type = MSPROF_REPORT_NODE_ATTR_INFO_TYPE;
            attr.threadId = launch.threadId;
            attr.timeStamp = event.timeStamp;
            const MsprofAttrInfo info{launch.itemId, OP_ATTR, MsprofGetHashId(parameters_.data(), parameters_.size())};
            static_assert(sizeof(info) <= sizeof(attr.data.info));
            attr.dataLen = sizeof(info);
            std::memcpy(attr.data.info, &info, sizeof(info));
            (void)MsprofReportCompactInfo(1, &attr, sizeof(attr));
        }
    }

    void ReportTraceParameters(uint64_t begin) const
    {
        // CANN allows 126 bytes in a stamp. Reassemble the JSON by launch and part.
        constexpr size_t maxMessageLength = 126;
        char message[maxMessageLength + 1];
        const auto id = sequence.fetch_add(1, std::memory_order_relaxed);
        auto* stamp = aclprofCreateStamp();
        if (stamp == nullptr) {
            return;
        }
        size_t offset = 0;
        for (unsigned part = 0; offset < parameters_.size(); ++part) {
            const int prefix = std::snprintf(message, sizeof(message), "950/FA3/%s launch=%llu part=%u begin=%llu ",
                                             scope_, static_cast<unsigned long long>(id), part,
                                             static_cast<unsigned long long>(begin));
            if (prefix < 0 || static_cast<size_t>(prefix) >= maxMessageLength) {
                break;
            }
            const size_t count = std::min(maxMessageLength - static_cast<size_t>(prefix), parameters_.size() - offset);
            std::memcpy(message + prefix, parameters_.data() + offset, count);
            const auto length = static_cast<uint32_t>(prefix + count);
            message[length] = '\0';
            if (aclprofSetStampTraceMessage(stamp, message, length) == ACL_SUCCESS) {
                (void)aclprofMark(stamp);
            }
            offset += count;
        }
        (void)aclprofDestroyStamp(stamp);
    }

    bool Append(const at::Tensor* tensor, uint32_t direction)
    {
        if (tensor == nullptr || !tensor->defined() || tensor->device().type() != at::kPrivateUse1 ||
            tensor->dim() > MSPROF_GE_TENSOR_DATA_SHAPE_LEN) {
            return false;
        }
        const auto sizes = tensor->sizes();
        if (std::any_of(sizes.begin(), sizes.end(),
                        [](int64_t size) { return size > std::numeric_limits<uint32_t>::max(); })) {
            return false;
        }
        auto& desc = tensors_.emplace_back();
        desc.type = direction;
        desc.format = static_cast<uint32_t>(at_npu::native::get_npu_format(*tensor));
        desc.dataType = static_cast<uint32_t>(ProfileDataType(tensor->scalar_type()));
        desc.shapeDim = static_cast<uint32_t>(tensor->dim());
        std::copy(sizes.begin(), sizes.end(), desc.shape);
        return true;
    }

    void AppendOutputs(std::initializer_list<const at::Tensor*> outputs)
    {
        for (const auto* tensor : outputs) {
            Append(tensor, MSPROF_GE_TENSOR_TYPE_OUTPUT);
        }
    }

    // The queued launch owns the descriptors and attributes.
    const char* scope_ = nullptr;
    std::vector<aclprofTensor> tensors_;
    std::string parameters_;
};

} // namespace fa3_profile
