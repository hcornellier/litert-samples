// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/// Native face detector: a worker isolate that turns camera frames into
/// faces with OpenCV preprocessing and a LiteRT `CompiledModel`.
///
/// Camera frames are packed on the UI isolate with flutter_litert's
/// [prepareCameraFrameFromImage] and sent with [cameraFrameRpcFields]
/// (`TransferableTypedData`, no copy). Color conversion, rotation, resize,
/// letterbox, inference and decoding all run in the worker.
///
/// Adapted from face_detection_tflite
/// (https://github.com/hugocornellier/face_detection_tflite).
library;

import 'dart:async';
import 'dart:isolate';
import 'dart:typed_data';
import 'dart:ui' show Offset, Rect;

import 'package:flutter_litert/native.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

import '../blazeface.dart';
import '../detector_config.dart';

/// Floats per face in a worker reply: score, box (4), keypoints (12).
const int _kFaceStride = 5 + kNumKeypoints * 2;

/// Detects faces in live camera frames on a background isolate.
class FaceDetector {
  FaceDetector._(this._worker, this.activeBackends);

  final _FaceDetectorWorker _worker;

  /// Accelerators the compiled model actually uses, for example `GPU` or
  /// `CPU`.
  final String activeBackends;

  /// Loads the model and starts the worker isolate.
  static Future<FaceDetector> create(AcceleratorChoice choice) async {
    // Google Play services LiteRT (when the Android app is built with it)
    // must be initialized on the main isolate before the worker compiles.
    final LiteRtRuntimeStatus status = await initializeAndroidRuntime(
      enableGpu: true,
    );
    if (!status.compiledModelReady) {
      throw StateError(
        'LiteRT runtime unavailable: ${status.compiledModelError ?? status}',
      );
    }
    final Uint8List modelBytes = await loadFaceDetectorModel();
    final _FaceDetectorWorker worker = _FaceDetectorWorker();
    await worker.initWorker(
      (SendPort sendPort) => Isolate.spawn(
        _detectionIsolateEntry,
        _StartupData(
          sendPort,
          TransferableTypedData.fromList(<Uint8List>[modelBytes]),
          choice.index,
        ),
        debugName: 'FaceDetector.detection',
      ),
      timeout: const Duration(seconds: 30),
      timeoutMessage: 'Detection isolate initialization timed out',
    );
    final String backends;
    try {
      backends = await worker.sendRequest<String>(
        'backends',
        const <String, dynamic>{},
      );
    } catch (_) {
      await worker.dispose();
      rethrow;
    }
    return FaceDetector._(worker, backends);
  }

  /// Detects faces in a `CameraImage` from the `camera` plugin.
  ///
  /// [rotation] turns the frame upright before detection and [maxDim]
  /// downscales it first. The returned faces are in pixels of that rotated,
  /// downscaled image, whose size flutter_litert's [detectionSize] gives.
  Future<List<Face>> detectFacesFromCameraImage(
    Object cameraImage, {
    CameraFrameRotation? rotation,
    int? maxDim,
  }) async {
    final CameraFrame? frame = prepareCameraFrameFromImage(
      cameraImage,
      rotation: rotation,
    );
    if (frame == null) return const <Face>[];
    final Float64List packed = await _worker.sendRequest<Float64List>(
      'detectCameraFrame',
      cameraFrameRpcFields(frame, <String, dynamic>{'maxDim': maxDim}),
    );
    return <Face>[
      for (int i = 0; i + _kFaceStride <= packed.length; i += _kFaceStride)
        Face(
          score: packed[i],
          boundingBox: Rect.fromLTRB(
            packed[i + 1],
            packed[i + 2],
            packed[i + 3],
            packed[i + 4],
          ),
          keypoints: <Offset>[
            for (int k = 0; k < kNumKeypoints; k++)
              Offset(packed[i + 5 + 2 * k], packed[i + 6 + 2 * k]),
          ],
        ),
    ];
  }

  /// Stops the worker and frees the model.
  Future<void> dispose() => _worker.disposeGracefully();
}

class _StartupData {
  const _StartupData(this.sendPort, this.modelBytes, this.choiceIndex);

  final SendPort sendPort;
  final TransferableTypedData modelBytes;
  final int choiceIndex;
}

class _FaceDetectorWorker extends IsolateWorkerBase {
  @override
  String get workerDisposeOp => 'dispose';
}

Future<void> _detectionIsolateEntry(_StartupData data) async {
  final SendPort mainSendPort = data.sendPort;
  final ReceivePort workerReceivePort = ReceivePort();

  final CompiledModel model;
  final ({int regressors, int scores}) outputs;
  try {
    model = await CompiledModel.fromBufferWithConfigAsync(
      data.modelBytes.materialize().asUint8List(),
      config: AcceleratorChoice.values[data.choiceIndex].config,
    );
    outputs = blazeFaceOutputIndices(
      model.inputByteSizes,
      model.outputByteSizes,
    );
  } catch (e) {
    mainSendPort.send(<String, dynamic>{'error': 'Model load failed: $e'});
    workerReceivePort.close();
    return;
  }
  final BlazeFaceDecoder decoder = BlazeFaceDecoder();
  final Float32List input = Float32List(kInputSize * kInputSize * 3);
  final AsyncLock lock = AsyncLock();

  mainSendPort.send(workerReceivePort.sendPort);

  serveIsolateRpc(
    mainSendPort: mainSendPort,
    receivePort: workerReceivePort,
    handlers: <String, IsolateRpcHandler>{
      'backends': (dynamic message) async {
        final List<String> names =
            model.accelerators
                .map((Accelerator a) => a.name.toUpperCase())
                .toList()
              ..sort();
        return names.join(' + ');
      },
      'detectCameraFrame': (dynamic message) {
        final Map<dynamic, dynamic> m = message as Map<dynamic, dynamic>;
        final Uint8List bytes = (m['bytes'] as TransferableTypedData)
            .materialize()
            .asUint8List();
        final cv.Mat mat = cameraFrameToBgrMat(
          cameraFrameFromRpcMessage(m, bytes),
          maxDim: m['maxDim'] as int?,
        );
        return lock.run(() async {
          try {
            final LetterboxParams lb = convertImageToTensor(mat, input);
            final List<Float32List> out = await model.runAsync(<Float32List>[
              input,
            ]);
            final List<Face> faces = decoder.decode(
              out[outputs.regressors],
              out[outputs.scores],
              lb,
              mat.cols,
              mat.rows,
            );
            return _packFaces(faces);
          } finally {
            mat.dispose();
          }
        });
      },
    },
    onDispose: () async => model.close(),
  );
}

Float64List _packFaces(List<Face> faces) {
  final Float64List out = Float64List(faces.length * _kFaceStride);
  int o = 0;
  for (final Face f in faces) {
    out[o++] = f.score;
    out[o++] = f.boundingBox.left;
    out[o++] = f.boundingBox.top;
    out[o++] = f.boundingBox.right;
    out[o++] = f.boundingBox.bottom;
    for (final Offset p in f.keypoints) {
      out[o++] = p.dx;
      out[o++] = p.dy;
    }
  }
  return out;
}

/// Letterboxes a BGR [src] into the 128x128 model input and writes the
/// `[-1, 1]` RGB tensor into [buffer]. Returns the letterbox geometry.
LetterboxParams convertImageToTensor(cv.Mat src, Float32List buffer) {
  final LetterboxParams lbp = letterboxFor(src.cols, src.rows);

  final bool needsResize =
      src.cols != lbp.newWidth || src.rows != lbp.newHeight;
  final cv.Mat resized = needsResize
      ? cv.resize(src, (
          lbp.newWidth,
          lbp.newHeight,
        ), interpolation: cv.INTER_LINEAR)
      : src;

  final bool needsPad =
      lbp.padTop != 0 ||
      lbp.padBottom != 0 ||
      lbp.padLeft != 0 ||
      lbp.padRight != 0;
  final cv.Mat padded = needsPad
      ? cv.copyMakeBorder(
          resized,
          lbp.padTop,
          lbp.padBottom,
          lbp.padLeft,
          lbp.padRight,
          cv.BORDER_CONSTANT,
          value: cv.Scalar.black,
        )
      : resized;
  if (needsResize && needsPad) resized.dispose();

  bgrMatToSignedFloat32(
    padded,
    totalPixels: kInputSize * kInputSize,
    buffer: buffer,
  );
  if (needsResize || needsPad) padded.dispose();
  return lbp;
}

/// Converts a continuous BGR `CV_8UC3` [cv.Mat] to a `[-1, 1]`-normalized
/// RGB float tensor using OpenCV SIMD kernels (BGR→RGB swap + scaled float
/// conversion) and a single memcpy into [buffer].
///
/// Falls back to the scalar Dart loop ([bgrBytesToSignedFloat32]) for
/// non-`CV_8UC3` or non-continuous inputs.
Float32List bgrMatToSignedFloat32(
  cv.Mat mat, {
  required int totalPixels,
  Float32List? buffer,
}) {
  // BGRA (4ch) and grayscale (1ch) inputs must be color-converted to 3-channel
  // BGR first: both the SIMD path below and the byte fallback assume 3
  // bytes/pixel, so a non-BGR stride overruns the buffer (BGRA) or under-reads
  // it (grayscale) and corrupts the tensor.
  cv.Mat? owned;
  cv.Mat src = mat;
  if (mat.type == cv.MatType.CV_8UC4) {
    src = owned = cv.cvtColor(mat, cv.COLOR_BGRA2BGR);
  } else if (mat.type == cv.MatType.CV_8UC1) {
    src = owned = cv.cvtColor(mat, cv.COLOR_GRAY2BGR);
  }
  try {
    if (src.type != cv.MatType.CV_8UC3 || !src.isContinuous) {
      return bgrBytesToSignedFloat32(
        bytes: src.data,
        totalPixels: totalPixels,
        buffer: buffer,
      );
    }
    final cv.Mat rgb = cv.cvtColor(src, cv.COLOR_BGR2RGB);
    final cv.Mat f32 = rgb.convertTo(
      cv.MatType.CV_32FC3,
      alpha: 1.0 / 127.5,
      beta: -1.0,
    );
    rgb.dispose();
    final Uint8List raw = f32.data;
    final Float32List view = Float32List.view(
      raw.buffer,
      raw.offsetInBytes,
      totalPixels * 3,
    );
    final Float32List tensor = buffer ?? Float32List(totalPixels * 3);
    tensor.setAll(0, view);
    f32.dispose();
    return tensor;
  } finally {
    owned?.dispose();
  }
}

/// Rebuilds a [cv.Mat] from a backend-neutral packed image [layout].
cv.Mat matFromPackedLayout(
  PackedImageLayout layout,
  Uint8List bytes,
  cv.MatType type,
) {
  final cv.Mat mat = cv.Mat.create(
    rows: layout.rows,
    cols: layout.cols,
    type: type,
  );
  try {
    layout.copyTo(mat.data, bytes);
    return mat;
  } catch (_) {
    mat.dispose();
    rethrow;
  }
}

/// Decodes a [CameraFrame] into a 3-channel BGR [cv.Mat].
///
/// The layout and safe operation order come from `flutter_litert`
/// ([CameraFrame.decodePlan]); this only maps that backend-neutral plan onto
/// OpenCV primitives. Equivalent to the previous inline conversion: for
/// 4-channel frames it resizes/rotates before dropping alpha; for packed YUV it
/// colour-converts first (the packed layout can't be resized).
cv.Mat cameraFrameToBgrMat(CameraFrame frame, {int? maxDim}) {
  final CameraFrameDecodePlan plan = frame.decodePlan();
  final cv.Mat source = matFromPackedLayout(
    plan.sourceLayout,
    frame.bytes,
    plan.sourceLayout.channels == 4 ? cv.MatType.CV_8UC4 : cv.MatType.CV_8UC1,
  );

  cv.Mat maybeResize(cv.Mat m) {
    if (maxDim == null || (m.cols <= maxDim && m.rows <= maxDim)) return m;
    final double scale = maxDim / (m.cols > m.rows ? m.cols : m.rows);
    final cv.Mat resized = cv.resize(m, (
      (m.cols * scale).toInt(),
      (m.rows * scale).toInt(),
    ), interpolation: cv.INTER_LINEAR);
    m.dispose();
    return resized;
  }

  int? rotateFlag() {
    return switch (plan.rotation) {
      CameraFrameRotation.cw90 => cv.ROTATE_90_CLOCKWISE,
      CameraFrameRotation.cw180 => cv.ROTATE_180,
      CameraFrameRotation.cw270 => cv.ROTATE_90_COUNTERCLOCKWISE,
      null => null,
    };
  }

  cv.Mat maybeRotate(cv.Mat m) {
    final int? flag = rotateFlag();
    if (flag == null) return m;
    final cv.Mat rotated = cv.rotate(m, flag);
    m.dispose();
    return rotated;
  }

  final int cvtCode = switch (plan.conversion) {
    CameraFrameConversion.bgra2bgr => cv.COLOR_BGRA2BGR,
    CameraFrameConversion.rgba2bgr => cv.COLOR_RGBA2BGR,
    CameraFrameConversion.yuv2bgrNv12 => cv.COLOR_YUV2BGR_NV12,
    CameraFrameConversion.yuv2bgrNv21 => cv.COLOR_YUV2BGR_NV21,
    CameraFrameConversion.yuv2bgrI420 => cv.COLOR_YUV2BGR_I420,
  };

  switch (plan.order) {
    case CameraFrameDecodeOrder.resizeRotateThenColorConvert:
      cv.Mat current = plan.hasStridePadding
          ? source.region(cv.Rect(0, 0, plan.visibleWidth, plan.visibleHeight))
          : source;

      if (maxDim != null && (current.cols > maxDim || current.rows > maxDim)) {
        final double scale =
            maxDim /
            (current.cols > current.rows ? current.cols : current.rows);
        final cv.Mat resized = cv.resize(current, (
          (current.cols * scale).toInt(),
          (current.rows * scale).toInt(),
        ), interpolation: cv.INTER_LINEAR);
        if (!identical(current, source)) current.dispose();
        current = resized;
      }

      final int? flag = rotateFlag();
      if (flag != null) {
        final cv.Mat rotated = cv.rotate(current, flag);
        if (!identical(current, source)) current.dispose();
        current = rotated;
      }

      final cv.Mat bgr = cv.cvtColor(current, cvtCode);
      if (!identical(current, source)) current.dispose();
      source.dispose();
      return bgr;

    case CameraFrameDecodeOrder.colorConvertThenResizeRotate:
      cv.Mat current = cv.cvtColor(source, cvtCode);
      source.dispose();
      current = maybeResize(current);
      current = maybeRotate(current);
      return current;
  }
}
