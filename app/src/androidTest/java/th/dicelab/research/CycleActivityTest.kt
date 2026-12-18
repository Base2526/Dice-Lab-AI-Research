package th.dicelab.research

import android.Manifest
import android.content.pm.PackageManager
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class CycleActivityTest {
    private fun find(view: View, name: String): View? {
        if(view is TextView && view.text.toString()==name) return view
        if(view is ViewGroup) for(i in 0 until view.childCount) {
            val child=find(view.getChildAt(i),name)
            if(child!=null) return child
        }
        return null
    }

    @Test fun continuousCameraRequiresCalibration() {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        assumeTrue(context.checkSelfPermission(Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED &&
            context.checkSelfPermission(Manifest.permission.RECORD_AUDIO)==PackageManager.PERMISSION_GRANTED)
        ActivityScenario.launch(CycleActivity::class.java).use { scenario ->
            scenario.onActivity {
                val root=it.window.decorView
                assertNotNull(find(root,"เก็บตัวอย่างฝาปิด"))
                assertFalse(find(root,"เริ่มวนอัตโนมัติ")!!.isEnabled)
                assertNotNull(find(root,"เก็บภาพขาวดำในกรอบหลังเปิดฝาเพื่อทวนผล"))
            }
        }
    }
}
