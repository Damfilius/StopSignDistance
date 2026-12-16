"""
Real-time video dehazing inference for NVIDIA Jetson using TensorRT.

Prerequisites (on Jetson):
1. Convert ONNX to TensorRT engine:
   /usr/src/tensorrt/bin/trtexec \
       --onnx=micro_dehaze_net.onnx \
       --saveEngine=micro_dehaze_net_fp16.engine \
       --fp16 \
       --workspace=1024

2. Or for INT8 (fastest):
   /usr/src/tensorrt/bin/trtexec \
       --onnx=micro_dehaze_net.onnx \
       --saveEngine=micro_dehaze_net_int8.engine \
       --int8 \
       --workspace=1024

3. Run this script:
   python jetson_inference.py --engine micro_dehaze_net_fp16.engine --source 0
   python jetson_inference.py --engine micro_dehaze_net_fp16.engine --source video.mp4
   python jetson_inference.py --model pytorch_model_fused.pth --source 0
   python jetson_inference.py --model pytorch_model_fused.pth --benchmark
   python jetson_inference.py --source hazy.mp4 --output dehazed.mp4
"""

import argparse
import time
import numpy as np

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def load_pytorch_model(model_path, device):
    """Load MicroDehazeNet weights.
    Auto-detects fused vs. normal weights:
      - Fused weights lack BN keys → replace BN with Identity before loading
      - Normal/checkpoint weights have BN keys → load directly
    """
    import torch.nn as nn
    from model import MicroDehazeNet

    model = MicroDehazeNet(base_channels=24, num_blocks=2)
    state = torch.load(model_path, map_location=device, weights_only=True)

    # Unwrap if it's a training checkpoint
    if 'model_state_dict' in state:
        state = state['model_state_dict']
    elif 'state_dict' in state:
        state = state['state_dict']

    # Detect fused weights: if BN keys are missing, replace BN with Identity
    has_bn_keys = any('norm.running_mean' in k for k in state.keys())
    if not has_bn_keys:
        print("Detected BN-fused weights — replacing BatchNorm with Identity")
        for module in model.modules():
            if hasattr(module, 'norm') and isinstance(module.norm, nn.BatchNorm2d):
                module.norm = nn.Identity()

    model.load_state_dict(state)
    model.to(device).eval()
    return model


def run_pytorch(model_path, source, resolution=512, output_path=None):
    """PyTorch inference with optional video saving."""
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_pytorch_model(model_path, device)
    if torch.cuda.is_available():
        model = model.half()

    cap = cv2.VideoCapture(source if not source.isdigit() else int(source))
    fps_history = []
    writer = None

    if output_path:
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, orig_fps, (orig_w, orig_h))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Saving dehazed video to: {output_path}")
        print(f"Input: {orig_w}x{orig_h} @ {orig_fps:.1f} FPS, {total_frames} frames")

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        tensor = torch.nn.functional.interpolate(tensor, (resolution, resolution), mode='bilinear', align_corners=False)
        if torch.cuda.is_available():
            tensor = tensor.cuda().half()

        with torch.no_grad():
            dehazed = model(tensor).clamp(0, 1)

        result = dehazed[0].float().cpu().permute(1, 2, 0).numpy() * 255
        result = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_RGB2BGR)
        result = cv2.resize(result, (frame.shape[1], frame.shape[0]))

        fps = 1.0 / max(time.time() - t0, 1e-6)
        fps_history.append(fps)
        frame_count += 1

        if writer:
            writer.write(result)
            if frame_count % 30 == 0:
                avg_fps = np.mean(fps_history[-30:])
                print(f"  Frame {frame_count}/{total_frames} | {avg_fps:.1f} FPS")
        else:
            avg_fps = np.mean(fps_history[-30:])
            cv2.putText(result, f"FPS: {avg_fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            comparison = np.hstack([
                cv2.resize(frame, (resolution, resolution)),
                cv2.resize(result, (resolution, resolution))
            ])
            cv2.imshow('Hazy | Dehazed', comparison)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"✓ Saved: {output_path} ({frame_count} frames, avg {np.mean(fps_history):.1f} FPS)")
    else:
        cv2.destroyAllWindows()
    print(f"Avg FPS: {np.mean(fps_history):.1f}")


def run_tensorrt(engine_path, source, resolution=512, output_path=None):
    """TensorRT inference (fastest, recommended for Jetson)."""
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit

    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, 'rb') as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    h_input = np.zeros((1, 3, resolution, resolution), dtype=np.float32)
    h_output = np.zeros((1, 3, resolution, resolution), dtype=np.float32)
    d_input = cuda.mem_alloc(h_input.nbytes)
    d_output = cuda.mem_alloc(h_output.nbytes)
    stream = cuda.Stream()

    cap = cv2.VideoCapture(source if not source.isdigit() else int(source))
    fps_history = []
    writer = None

    if output_path:
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, orig_fps, (orig_w, orig_h))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Saving dehazed video to: {output_path}")

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        resized = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (resolution, resolution))
        h_input[0] = resized.transpose(2, 0, 1).astype(np.float32) / 255.0

        cuda.memcpy_htod_async(d_input, h_input, stream)
        context.execute_async_v2([int(d_input), int(d_output)], stream.handle)
        cuda.memcpy_dtoh_async(h_output, d_output, stream)
        stream.synchronize()

        result = np.clip(h_output[0].transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        result = cv2.resize(result, (frame.shape[1], frame.shape[0]))

        fps = 1.0 / max(time.time() - t0, 1e-6)
        fps_history.append(fps)
        frame_count += 1

        if writer:
            writer.write(result)
            if frame_count % 30 == 0:
                avg_fps = np.mean(fps_history[-30:])
                print(f"  Frame {frame_count}/{total_frames} | {avg_fps:.1f} FPS")
        else:
            avg_fps = np.mean(fps_history[-30:])
            cv2.putText(result, f"FPS: {avg_fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            comparison = np.hstack([
                cv2.resize(frame, (resolution, resolution)),
                cv2.resize(result, (resolution, resolution))
            ])
            cv2.imshow('Hazy | Dehazed', comparison)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"✓ Saved: {output_path} ({frame_count} frames, avg {np.mean(fps_history):.1f} FPS)")
    else:
        cv2.destroyAllWindows()
    print(f"Avg FPS: {np.mean(fps_history):.1f}")


def benchmark_latency(model_path=None, engine_path=None, resolution=512, runs=200):
    """Benchmark inference latency."""
    import torch

    if engine_path:
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit

            logger = trt.Logger(trt.Logger.WARNING)
            with open(engine_path, 'rb') as f:
                engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
            context = engine.create_execution_context()

            h_input = np.random.randn(1, 3, resolution, resolution).astype(np.float32)
            h_output = np.zeros_like(h_input)
            d_input = cuda.mem_alloc(h_input.nbytes)
            d_output = cuda.mem_alloc(h_output.nbytes)
            stream = cuda.Stream()

            for _ in range(20):
                cuda.memcpy_htod_async(d_input, h_input, stream)
                context.execute_async_v2([int(d_input), int(d_output)], stream.handle)
                stream.synchronize()

            times = []
            for _ in range(runs):
                t0 = time.time()
                cuda.memcpy_htod_async(d_input, h_input, stream)
                context.execute_async_v2([int(d_input), int(d_output)], stream.handle)
                stream.synchronize()
                times.append(time.time() - t0)

            avg_ms = np.mean(times) * 1000
            print(f"TensorRT @{resolution}x{resolution}: {avg_ms:.2f}ms ({1000/avg_ms:.1f} FPS)")
            return
        except ImportError:
            print("TensorRT not available, using PyTorch")

    if model_path:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = load_pytorch_model(model_path, device)
        if torch.cuda.is_available():
            model = model.half()

        dummy = torch.randn(1, 3, resolution, resolution).to(device)
        if torch.cuda.is_available():
            dummy = dummy.half()

        for _ in range(20):
            with torch.no_grad():
                model(dummy)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        times = []
        for _ in range(runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                model(dummy)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.time() - t0)

        avg_ms = np.mean(times) * 1000
        print(f"PyTorch ({device}) @{resolution}x{resolution}: {avg_ms:.2f}ms ({1000/avg_ms:.1f} FPS)")


if __name__ == '__main__':
    import torch

    parser = argparse.ArgumentParser(description='MicroDehazeNet Jetson Inference')
    parser.add_argument('--engine', type=str, help='TensorRT engine path')
    parser.add_argument('--model', type=str, default='pytorch_model_fused.pth',
                        help='PyTorch model path (default: pytorch_model_fused.pth)')
    parser.add_argument('--source', type=str, default='0',
                        help='Video source (camera index or video file path)')
    parser.add_argument('--output', type=str, default=None,
                        help='Save dehazed video to file (e.g. dehazed.mp4)')
    parser.add_argument('--resolution', type=int, default=512,
                        help='Processing resolution (default: 512)')
    parser.add_argument('--benchmark', action='store_true',
                        help='Run latency benchmark')
    args = parser.parse_args()

    if args.benchmark:
        benchmark_latency(args.model, args.engine, args.resolution)
    elif args.engine:
        run_tensorrt(args.engine, args.source, args.resolution, args.output)
    else:
        run_pytorch(args.model, args.source, args.resolution, args.output)
