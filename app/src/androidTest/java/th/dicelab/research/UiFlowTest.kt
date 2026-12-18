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
class UiFlowTest {
    private fun find(view: View, text: String): View? {
        if(view is TextView && view.text.toString()==text) return view
        if(view is ViewGroup) for(i in 0 until view.childCount) {
            val match=find(view.getChildAt(i),text)
            if(match!=null) return match
        }
        return null
    }
    private fun hasPrefix(view: View, prefix: String): Boolean {
        if(view is TextView && view.text.toString().startsWith(prefix)) return true
        if(view is ViewGroup) for(i in 0 until view.childCount)
            if(hasPrefix(view.getChildAt(i),prefix)) return true
        return false
    }
    private fun click(s: ActivityScenario<MainActivity>, text: String) {
        var found=false
        s.onActivity { a ->
            val v=find(a.window.decorView,text)
            if(v!=null) { found=true; v.performClick() }
        }
        assertTrue("Missing view: $text",found)
    }
    private fun dialogClick(text: String): Boolean {
        val ui=InstrumentationRegistry.getInstrumentation().uiAutomation
        val root=ui.rootInActiveWindow ?: return false
        val nodes=root.findAccessibilityNodeInfosByText(text)
        val node=nodes.firstOrNull { it.text?.toString()==text } ?: return false
        return node.performAction(android.view.accessibility.AccessibilityNodeInfo.ACTION_CLICK) ||
            (node.parent?.performAction(android.view.accessibility.AccessibilityNodeInfo.ACTION_CLICK) ?: false)
    }
    private fun launch(): ActivityScenario<MainActivity> {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        val intent=android.content.Intent(context,MainActivity::class.java)
            .putExtra("in_memory_test_database",true)
        return ActivityScenario.launch(intent)
    }
    private fun waitDialog(text: String): Boolean {
        repeat(20) {
            if(dialogClick(text)) return true
            Thread.sleep(150)
        }
        return false
    }
    @Test fun homeAndSettings() {
        launch().use { s ->
            s.onActivity { assertNotNull(find(it.window.decorView,"เปิดกล้องและเริ่มทดลอง")) }
            click(s,"ตั้งค่า")
            assertTrue(waitDialog("เสร็จ"))
            click(s,"สถิติ")
        }
    }
    @Test fun manualRoundFlowWithCameraPermission() {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        assumeTrue(context.checkSelfPermission(Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED &&
            context.checkSelfPermission(Manifest.permission.RECORD_AUDIO)==PackageManager.PERMISSION_GRANTED)
        launch().use { s ->
            click(s,"เปิดกล้องและเริ่มทดลอง")
            // A missing microphone permission may bring up a system permission prompt.
            var visible=false
            repeat(30) {
                if(!visible) {
                    s.onActivity { a -> visible=find(a.window.decorView,"เริ่มชุด 10 รอบ")!=null }
                    if(!visible) Thread.sleep(200)
                }
            }
            assumeTrue("Camera page requires camera and microphone permission choices",visible)
            click(s,"เริ่มชุด 10 รอบ")
            Thread.sleep(400)
            assertTrue(waitDialog("เริ่มโดยข้ามเสียง"))
            Thread.sleep(300)
            click(s,"เริ่ม / จบรอบเอง")
            click(s,"เริ่ม / จบรอบเอง")
            var locked=false
            repeat(30) {
                if(!locked) {
                    s.onActivity { a -> locked=find(a.window.decorView,"รอบ 1/10 · ล็อกคำประเมินแล้ว เปิดแก้วและกรอกผลจริง")!=null }
                    if(!locked) Thread.sleep(200)
                }
            }
            assertTrue(locked)
            click(s,"บันทึกผลจริง")
            assertTrue(waitDialog("บันทึก"))
            var next=false
            repeat(30) {
                if(!next) {
                    s.onActivity { a -> next=hasPrefix(a.window.decorView,"รอบ 2/10") }
                    if(!next) Thread.sleep(200)
                }
            }
            assertTrue(next)
            click(s,"จบชุด")
        }
    }

    @Test fun quickRoundWithCameraPermission() {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        assumeTrue(context.checkSelfPermission(Manifest.permission.CAMERA)==PackageManager.PERMISSION_GRANTED &&
            context.checkSelfPermission(Manifest.permission.RECORD_AUDIO)==PackageManager.PERMISSION_GRANTED)
        launch().use { s ->
            click(s,"ทดลองด่วน · เปิดกล้อง")
            var ready=false
            repeat(90) {
                if(!ready) {
                    s.onActivity { a -> ready=hasPrefix(a.window.decorView,"รอบ 1/10 · รอเขย่า") }
                    if(!ready) Thread.sleep(200)
                }
            }
            assertTrue("Quick calibration and camera ready",ready)
            click(s,"เริ่ม / จบรอบเอง"); click(s,"เริ่ม / จบรอบเอง")
            var locked=false
            repeat(30) {
                if(!locked) {
                    s.onActivity { a -> locked=find(a.window.decorView,"รอบ 1/10 · ล็อกคำประเมินแล้ว เปิดแก้วและกรอกผลจริง")!=null }
                    if(!locked) Thread.sleep(200)
                }
            }
            assertTrue(locked)
            click(s,"บันทึกผลจริง"); assertTrue(waitDialog("บันทึก"))
        }
    }
}
