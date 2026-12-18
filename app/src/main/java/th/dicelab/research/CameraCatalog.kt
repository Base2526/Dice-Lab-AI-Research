package th.dicelab.research

import android.hardware.camera2.CameraCharacteristics
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.CameraInfo
import androidx.camera.core.CameraSelector
import androidx.camera.lifecycle.ProcessCameraProvider

data class CameraChoice(val id: String, val facing: Int?) {
    val label get() = when (facing) {
        CameraCharacteristics.LENS_FACING_FRONT -> "หน้า"
        CameraCharacteristics.LENS_FACING_BACK -> "หลัง"
        CameraCharacteristics.LENS_FACING_EXTERNAL -> "ภายนอก"
        else -> "ไม่ระบุทิศทาง"
    } + " · ID $id"
}

/** Cameras exposed to Android/CameraX. Wi-Fi action cameras require a separate vendor SDK. */
@androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
object CameraCatalog {
    private fun id(info: CameraInfo) = Camera2CameraInfo.from(info).cameraId
    fun choices(provider: ProcessCameraProvider): List<CameraChoice> =
        provider.availableCameraInfos.mapNotNull { info ->
            runCatching {
                val c=Camera2CameraInfo.from(info)
                CameraChoice(c.cameraId,c.getCameraCharacteristic(CameraCharacteristics.LENS_FACING))
            }.getOrNull()
        }.distinctBy { it.id }.sortedBy { it.id }

    fun selector(cameraId: String): CameraSelector = CameraSelector.Builder()
        .addCameraFilter { infos -> infos.filter { runCatching { id(it)==cameraId }.getOrDefault(false) } }
        .build()
}
