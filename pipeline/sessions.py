"""
ORT session factory with KleidiAI-tuned CPU provider options.

KleidiAI micro-kernels (i8mm, SVE2, dotprod) are activated automatically
when onnxruntime >= 1.19 is built with -DKLEIDIAI=ON on aarch64.
Verify dispatch at runtime with: KLEIDIAI_VERBOSE=1 python infer.py <img>
"""
import os
import onnxruntime as ort


def _cpu_ep_options() -> dict:
    return {
        "intra_op_num_threads": str(os.cpu_count() or 4),
        "arena_extend_strategy": "kSameAsRequested",
    }


def make_session(model_path: str, enable_profiling: bool = False) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.intra_op_num_threads = os.cpu_count() or 4
    so.execution_mode = ort.ExecutionMode.ORT_PARALLEL

    if enable_profiling:
        so.enable_profiling = True
        so.profile_file_prefix = model_path.replace(".onnx", "_profile")

    available = ort.get_available_providers()
    providers = (
        ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        if "CoreMLExecutionProvider" in available
        else ["CPUExecutionProvider"]
    )
    provider_options = (
        [{}, _cpu_ep_options()] if len(providers) == 2 else [_cpu_ep_options()]
    )

    return ort.InferenceSession(
        model_path,
        sess_options=so,
        providers=providers,
        provider_options=provider_options,
    )
