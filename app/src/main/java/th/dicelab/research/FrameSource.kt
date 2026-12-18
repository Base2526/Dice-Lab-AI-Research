package th.dicelab.research

import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer
import java.util.concurrent.Executor

/** A luminance plane valid only during the frame callback.
 * The source owns its buffer. Camera time may use a device-specific clock.
 */
data class LumaFrame(
    val bytes: ByteBuffer, val width: Int, val height: Int,
    val rowStride: Int, val pixelStride: Int, val rotation: Int,
    val cameraTimestampNs: Long
) {
    init {
        require(width>0 && height>0 && rowStride>0 && pixelStride>0)
        require(rotation in setOf(0,90,180,270))
        require((height-1L)*rowStride+(width-1L)*pixelStride < bytes.remaining())
    }
    companion object {
        fun from(image: ImageProxy): LumaFrame {
            val plane=image.planes[0]
            return LumaFrame(plane.buffer.duplicate(),image.width,image.height,
                plane.rowStride,plane.pixelStride,image.imageInfo.rotationDegrees,image.imageInfo.timestamp)
        }
    }
}

/** A vendor decoder can deliver luminance frames through the same contract. */
interface FrameSource {
    fun start(onFrame: (LumaFrame)->Unit, onError: (Throwable)->Unit)
    fun stop()
}

class CameraXFrameSource(private val analysis: ImageAnalysis, private val executor: Executor): FrameSource {
    override fun start(onFrame: (LumaFrame)->Unit, onError: (Throwable)->Unit) {
        analysis.setAnalyzer(executor) { image ->
            try { onFrame(LumaFrame.from(image)) }
            catch(e: Exception) { onError(e) }
            finally { image.close() }
        }
    }
    override fun stop() { analysis.clearAnalyzer() }
}
