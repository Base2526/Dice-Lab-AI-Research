package th.dicelab.research

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.abs
import java.nio.ByteBuffer

@RunWith(AndroidJUnit4::class)
class VisionRuntimeTest {
    @Test fun lumaFramesSupportPaddedRowsAndRotation() {
        val bytes=ByteBuffer.allocate(8*6)
        for(i in 0 until bytes.capacity()) bytes.put(i,100.toByte())
        val tracker=VisionTracker(false)
        val result=tracker.analyze(LumaFrame(bytes,6,6,8,1,90,123L))
        assertEquals(100.0,result.brightness,1e-9)
        assertEquals(123L,result.cameraNs)
        try { LumaFrame(ByteBuffer.allocate(4),6,6,8,1,0,0); fail("Short buffer") }
        catch(expected: IllegalArgumentException) { }
    }
    @Test fun opticalFlowTracksTexturedRegions() {
        assertTrue("OpenCV native runtime",OpticalFlow.available)
        val w=96; val h=128
        val image=IntArray(w*h) { i ->
            val x=i%w; val y=i/w
            (x*37+y*53+x*y*13) and 255
        }
        val flow=OpticalFlow()
        val same=flow.measure(image,image,w,h,.5f,.5f)
        assertTrue("foreground points",same.foregroundPoints>=4)
        assertTrue("background points",same.backgroundPoints>=4)
        assertTrue("stationary frame",same.relativeSpeed<.5)
        assertTrue(same.quality in 0.0..1.0)
        val shifted=image.copyOf()
        for(y in 45..83) for(x in 34..62) shifted[y*w+x]=image[y*w+x-1]
        val moved=flow.measure(image,shifted,w,h,.5f,.5f)
        assertTrue(moved.relativeSpeed.isFinite())
        assertTrue(moved.quality in 0.0..1.0)
    }

    @Test fun litertMatchesPythonAndKotlin() {
        val context=InstrumentationRegistry.getInstrumentation().context
        val pack=context.assets.open("synthetic-litert-fixture.zip").use {
            ModelPackage.unzip(ModelPackage.readLimited(it))
        }
        // This synthetic fixture is confined to the test APK. Production import rejects it.
        val json=JSONObject(pack.getValue("model.json").toString(Charsets.UTF_8))
        assertTrue(json.getBoolean("synthetic"))
        json.put("synthetic",false)
        val model=CountModel.parse(json.toString())
        try {
            model.attachLite(pack.getValue("model.tflite"),pack.getValue("golden.json").toString(Charsets.UTF_8))
            assertEquals("LiteRT CPU",model.runtimeName)
            val x=DoubleArray(Features.names.size)
            val actual=model.infer(x); val expected=model.reference(x)
            for(i in 0..5) for(j in 0..3)
                assertTrue(abs(actual[i].countProbabilities[j]-expected[i].countProbabilities[j])<.001)
        } finally { model.close() }
    }

    @Test fun syntheticPackagesCannotBeImported() {
        val context=InstrumentationRegistry.getInstrumentation().context
        val pack=context.assets.open("synthetic-litert-fixture.zip").use {
            ModelPackage.unzip(ModelPackage.readLimited(it))
        }
        try {
            CountModel.parse(pack.getValue("model.json").toString(Charsets.UTF_8))
            fail("Synthetic model must be rejected")
        } catch(expected: IllegalArgumentException) { }
    }
}
