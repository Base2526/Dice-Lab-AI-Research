package th.dicelab.research

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Bundle
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.*
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FileOutputOptions
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.lifecycleScope
import androidx.room.Room
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors
import kotlin.math.*

class MainActivity : ComponentActivity() {
    private val navy=0xff102332.toInt()
    private val mint=0xff65d8bc.toInt()
    private val pale=0xffe9f1ec.toInt()
    private val muted=0xffa7c6cb.toInt()
    private lateinit var db: LabDatabase
    @Volatile private var vision=VisionTracker()
    private val audio=AudioEngine()
    private val phoneMotion by lazy { PhoneMotion(this) }
    private val analysis=Executors.newSingleThreadExecutor()
    private var provider: ProcessCameraProvider?=null
    private var frameSource: FrameSource?=null
    private var boundCamera: androidx.camera.core.Camera?=null
    private var front=false
    private var cameraId: String?=null
    private var cameraLabel="กล้องเริ่มต้น"
    private var torch=false
    private var exposureLocked=false
    @Volatile private var exposureNs: Long?=null
    @Volatile private var focusState: Int?=null
    private var requestedFps=30
    private var video: VideoCapture<Recorder>?=null
    private var recording: Recording?=null
    private var preview: PreviewView?=null
    private var overlay: RoiView?=null
    private var graph: SignalView?=null
    private var status: TextView?=null
    private var roundStrip: TextView?=null
    private val roundMarks=Array(10) { "·" }
    private var result: TextView?=null
    private var cameraPage=false
    private var armed=false
    private var shaking=false
    private var busy=false
    private var waiting: RoundRecord?=null
    private var session=""
    private var round=1
    private var selected=false
    private var stopAfterRound=false
    private var quickMode=false
    private var quickPending=false
    private var roiTouched=false
    private var quickJob: Job?=null
    private var quickSession=""
    private var quickRows: List<RoundRecord> = emptyList()
    private var quickProfileAt=0L
    private val sessionTotal get()=10
    private var started=0L
    private var lastMotion=0L
    private var lastUi=0L
    private var priorFrameNs=0L
    private var analysisFps=0.0
    private var high=0
    private var features=RoundFeatures()
    private val machine=RoundStateMachine()
    private val models=mutableMapOf<String,CountModel>()
    private var activePolicy=""
    private var qualityLine: TextView?=null
    private var calibrateButton: Button?=null
    private var noiseCategory="unlabelled"
    private var environmentId="unlabelled"
    private var useAudio=false
    private var lastDistribution: DoubleArray?=null
    private var lastDistributionNumber: Int?=null

    private var rawAudio=false
    private var rawVideo=false
    private var target=4
    private var mediaPrefix: String?=null
    private var lastFrame: MotionFrame?=null
    private val prefs by lazy { getSharedPreferences("settings",MODE_PRIVATE) }
    private fun dp(x: Int)=(x*resources.displayMetrics.density+.5f).toInt()
    private fun label(s: String,size: Int,color: Int=pale)=TextView(this).apply { text=s; textSize=size.toFloat(); setTextColor(color); setPadding(dp(4),dp(3),dp(4),dp(3)) }
    private fun column()=LinearLayout(this).apply {
        orientation=LinearLayout.VERTICAL; setBackgroundColor(navy)
        setPadding(dp(14),dp(10),dp(14),dp(10))
        androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(this) { v,insets ->
            val bars=insets.getInsets(androidx.core.view.WindowInsetsCompat.Type.systemBars() or
                androidx.core.view.WindowInsetsCompat.Type.displayCutout())
            v.setPadding(dp(14)+bars.left,dp(10)+bars.top,dp(14)+bars.right,dp(10)+bars.bottom)
            insets
        }
    }
    private fun button(s: String,action: ()->Unit)=Button(this).apply {
        text=s; if(s.endsWith(" FPS")) tag="fps"; textSize=14f; isAllCaps=false; setTextColor(navy); backgroundTintList=android.content.res.ColorStateList.valueOf(mint)
        setOnClickListener { action() }
    }
    private fun row(vararg views: View)=LinearLayout(this).apply {
        orientation=LinearLayout.HORIZONTAL
        views.forEach { addView(it,LinearLayout.LayoutParams(0,dp(48),1f)) }
    }
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        vision=VisionTracker(prefs.getBoolean("opencv",true))
        val testDatabase=(applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE)!=0 &&
            intent.getBooleanExtra("in_memory_test_database",false)
        db=if(testDatabase) Room.inMemoryDatabaseBuilder(applicationContext,LabDatabase::class.java).build()
            else Room.databaseBuilder(applicationContext,LabDatabase::class.java,"dice-research.db")
                .addMigrations(MIGRATION_1_2,MIGRATION_2_3).build()
        rawAudio=prefs.getBoolean("audio",false); rawVideo=prefs.getBoolean("video",false)
        target=prefs.getInt("target",4)
        noiseCategory=prefs.getString("noise_category","unlabelled") ?: "unlabelled"
        environmentId=prefs.getString("environment_id","unlabelled") ?: "unlabelled"
        activePolicy=prefs.getString("active_policy","") ?: ""
        listOf("model.json","model-fusion.json","model-image_only.json","model-audio_only.json").forEach { name ->
            runCatching { File(filesDir,name).takeIf { it.exists() }?.let {
                val m=CountModel.parse(it.readText())
                val bin=File(filesDir,"model-${m.modality}.tflite")
                val golden=File(filesDir,"model-${m.modality}.golden.json")
                if(bin.exists() && golden.exists()) runCatching { m.attachLite(bin.readBytes(),golden.readText()) }
                models.put(m.modality,m)?.close()
            } }
        }
        home()
    }
    private fun home() {
        closeCamera()
        cameraPage=false; armed=false; shaking=false; quickMode=false; quickPending=false; machine.reset()
        val root=column()
        root.addView(label("DICE LAB",30,mint))
        root.addView(label("AI Research Pro",22))
        root.addView(label("ติดตามภาพ · ${vision.backend}",14,muted))
        root.addView(label("ห้องทดลองภาพและเสียงสำหรับลูกเต๋า 3 ลูก",16,muted))
        root.addView(Space(this),LinearLayout.LayoutParams(1,dp(24)))
        root.addView(button("ทดลองวนอัตโนมัติ · ปิดฝา–เขย่า–เปิดฝา") {
            startActivity(android.content.Intent(this,CycleActivity::class.java))
        })
        root.addView(button("ทดลองด่วน · เปิดกล้อง") { quickMode=true; quickPending=true; requestCamera() })
        root.addView(button("เปิดกล้องและเริ่มทดลอง") { quickMode=false; quickPending=false; requestCamera() })
        root.addView(row(button("สถิติ") { statistics() },button("ตั้งค่า") { settings() }))
        root.addView(button("โหมดสาธิต") { demo() })
        root.addView(label("โอกาสพื้นฐานของเลขเดียวใน 3 ลูก 42.13% เมื่อยุติธรรมและเป็นอิสระ",15,muted))
        root.addView(label("โมเดล  "+(if(models.isEmpty()) "ไม่มีโมเดล" else models.values.joinToString { "${it.modality} · ${it.runtimeName} · ${if(it.modality in availableModels() && it.policyId==activePolicy) "พร้อมใช้ในชุดที่ตรวจรับ" else "ยังไม่พร้อมใช้"}" }),15,muted))
        if(availableModels().isEmpty()) root.addView(label("ยังประเมินความแม่นยำไม่ได้",15,0xffffc857.toInt()))
        root.addView(label("ผลจำลองไม่ยืนยันแต้มใต้แก้วทึบ ต้องทดสอบด้วยผลจริง",14,muted))
        setContentView(root)
    }
    private val permissions=registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { grants ->
        if(grants[Manifest.permission.CAMERA]==true || granted(Manifest.permission.CAMERA)) cameraScreen()
        else toast("ต้องอนุญาตกล้องเพื่อเริ่มทดลอง")
    }
    private fun granted(p: String)=ContextCompat.checkSelfPermission(this,p)==PackageManager.PERMISSION_GRANTED
    private fun requestCamera() {
        val missing=listOf(Manifest.permission.CAMERA,Manifest.permission.RECORD_AUDIO).filterNot(::granted)
        if(missing.isEmpty()) cameraScreen() else permissions.launch(missing.toTypedArray())
    }
    private fun toast(s: String)=Toast.makeText(this,s,Toast.LENGTH_SHORT).show()
    private fun cameraScreen() {
        cameraPage=true; armed=false; shaking=false; waiting=null; busy=false; roiTouched=false
        quickSession=""; quickRows=emptyList()
        val root=column()
        root.addView(label("กล้องทดลอง  /  Dice Lab",21,mint))
        root.addView(row(button("เลือกกล้อง") {
            if(armed || shaking || waiting!=null) toast("จบชุดทดลองก่อนสลับกล้อง")
            else chooseCamera()
        },button("ไฟแฟลช") {
            val camera=boundCamera
            if(camera==null || !camera.cameraInfo.hasFlashUnit()) toast("กล้องนี้ไม่มีแฟลช")
            else { torch=!torch; camera.cameraControl.enableTorch(torch) }
        },button("$requestedFps FPS") {
            if(armed || shaking || waiting!=null) toast("จบชุดทดลองก่อนเปลี่ยน FPS")
            else {
                val next=if(requestedFps==30) 60 else 30
                if(next==60 && supportedFps(60)==null) toast("กล้องนี้ไม่รายงานช่วง 60 FPS")
                else { requestedFps=next; preview?.let(::bindCamera); cameraScreenRefreshControls() }
            }
        },button("ล็อกแสง") { toggleExposure() }))
        roundStrip=label("รอบ  1 · 2 · 3 · 4 · 5 · 6 · 7 · 8 · 9 · 10",13,muted)
        root.addView(roundStrip)
        qualityLine=label("เสียงยังไม่สอบเทียบ · กดสอบเทียบก่อนเริ่ม",13,0xffffc857.toInt())
        root.addView(qualityLine)
        val cal=button("สอบเทียบเสียง 8 วิ") { calibrateNoise() }; calibrateButton=cal
        root.addView(row(cal,button("หยุดไมค์") {
            if(armed || shaking || waiting!=null) toast("จบชุดทดลองก่อนหยุดไมค์")
            else { audio.stop(); toast("หยุดไมโครโฟนแล้ว") }
        }))
        root.addView(button("แนะนำกรอบแก้วจากภาพ") {
            if(armed || shaking || waiting!=null) toast("จบชุดก่อนเปลี่ยนกรอบ")
            else {
                val suggestion=vision.suggestCup()
                if(suggestion==null) toast("ยังหากรอบไม่ได้ · แตะภาพเพื่อเลือกเอง")
                else android.app.AlertDialog.Builder(this).setTitle("ยืนยันกรอบที่แนะนำ")
                    .setMessage("จุดกึ่งกลาง ${"%.0f".format(suggestion.x*100)}%, ${"%.0f".format(suggestion.y*100)}% · กรุณาตรวจว่าเป็นแก้วจริง")
                    .setNegativeButton("ยกเลิก",null).setPositiveButton("ใช้กรอบนี้") { _,_ ->
                        vision.select(suggestion.x,suggestion.y); toast("เลือกกรอบแล้ว")
                    }.show()
            }
        })
        val frame=FrameLayout(this)
        val pv=PreviewView(this).apply {
            scaleType=PreviewView.ScaleType.FILL_CENTER
            implementationMode=PreviewView.ImplementationMode.COMPATIBLE
        }
        preview=pv; frame.addView(pv,FrameLayout.LayoutParams(-1,-1))
        val roi=RoiView(); overlay=roi; frame.addView(roi,FrameLayout.LayoutParams(-1,-1))
        root.addView(frame,LinearLayout.LayoutParams(-1,0,1f))
        status=label("จัดกรอบให้ตรงกับแก้ว แล้วเริ่มชุดทดลอง",15,muted); root.addView(status)
        graph=SignalView(); root.addView(graph,LinearLayout.LayoutParams(-1,dp(64)))
        result=label("ยังไม่มีผลประเมิน",18); root.addView(result)
        result?.setOnClickListener { calculator(lastDistribution) }
        root.addView(row(button("สเปกตรัมเสียง") {
            showSpectrum(true)
        },button("จำลอง 3D") {
            android.app.AlertDialog.Builder(this).setTitle("ภาพจำลอง MuJoCo · ตัวอย่าง")
                .setView(ReplayView(this).apply { minimumHeight=dp(300) })
                .setPositiveButton("ปิด",null).show()
        }))
        val startButton=if(quickMode) button("ทดลองด่วนรอบถัดไป") {
            if(armed || shaking || waiting!=null || busy) toast("จบรอบปัจจุบันก่อน")
            else preview?.let(::startQuickWhenReady)
        } else button("เริ่มชุด 10 รอบ") { startSession() }
        root.addView(row(startButton,button("บันทึกผลจริง") { truthDialog() }))
        root.addView(row(button("เริ่ม / จบรอบเอง") { manualRound() },button("จบชุด") { stopSession() },
            button("ปิดกล้อง") {
                if(armed || shaking || waiting!=null || busy) toast("กดจบชุดหรือบันทึกผลรอบปัจจุบันก่อน")
                else home()
            }))
        setContentView(root)
        bindCamera(pv)
    }
    private fun chooseCamera() {
        val cameras=provider?.let(CameraCatalog::choices).orEmpty()
        if(cameras.isEmpty()) { toast("ยังไม่พบกล้องที่ Android เปิดให้ใช้งาน"); return }
        val labels=cameras.map { it.label }.toTypedArray()
        android.app.AlertDialog.Builder(this).setTitle("เลือกกล้องที่ Android ตรวจพบ")
            .setItems(labels) { _,i ->
                cameraId=cameras[i].id; cameraLabel=cameras[i].label; torch=false
                front=cameras[i].facing==android.hardware.camera2.CameraCharacteristics.LENS_FACING_FRONT
                requestedFps=30
                preview?.let(::bindCamera)
            }.setNegativeButton("ปิด",null).show()
    }
    @androidx.annotation.OptIn(androidx.camera.camera2.interop.ExperimentalCamera2Interop::class)
    private fun toggleExposure() {
        val camera=boundCamera ?: return
        if(armed || shaking || waiting!=null) { toast("จบชุดก่อนเปลี่ยนค่าแสง"); return }
        try {
            val info=androidx.camera.camera2.interop.Camera2CameraInfo.from(camera.cameraInfo)
            val supported=info.getCameraCharacteristic(android.hardware.camera2.CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE)==true
            if(!supported) { toast("กล้องไม่รองรับการล็อกแสง"); return }
            val next=!exposureLocked
            val options=androidx.camera.camera2.interop.CaptureRequestOptions.Builder()
                .setCaptureRequestOption(android.hardware.camera2.CaptureRequest.CONTROL_AE_LOCK,next).build()
            val future=androidx.camera.camera2.interop.Camera2CameraControl.from(camera.cameraControl)
                .addCaptureRequestOptions(options)
            future.addListener({
                if(runCatching { future.get(); true }.getOrDefault(false)) {
                    exposureLocked=next; toast(if(next) "ล็อกแสงแล้ว" else "ปลดล็อกแสงแล้ว")
                } else toast("เปลี่ยนการล็อกแสงไม่ได้")
            },ContextCompat.getMainExecutor(this))
        } catch(e: Exception) { toast("กล้องไม่รองรับการล็อกแสง") }
    }
    private fun cameraScreenRefreshControls() {
        val root=preview?.rootView ?: return
        fun visit(v: View) {
            if(v is Button && v.tag=="fps") v.text="$requestedFps FPS"
            if(v is ViewGroup) for(i in 0 until v.childCount) visit(v.getChildAt(i))
        }
        visit(root)
    }
    private fun supportedFps(fps: Int): android.util.Range<Int>? = runCatching {
        val cm=getSystemService(android.hardware.camera2.CameraManager::class.java)
        val facing=if(front) android.hardware.camera2.CameraCharacteristics.LENS_FACING_FRONT else android.hardware.camera2.CameraCharacteristics.LENS_FACING_BACK
        cm.cameraIdList.asSequence().filter { cameraId==null || it==cameraId }.map { cm.getCameraCharacteristics(it) }
            .filter { cameraId!=null || it.get(android.hardware.camera2.CameraCharacteristics.LENS_FACING)==facing }
            .flatMap { it.get(android.hardware.camera2.CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)?.asSequence() ?: emptySequence() }
            .filter { it.upper==fps && it.lower==fps }.firstOrNull()
    }.getOrNull()
    @androidx.annotation.OptIn(androidx.camera.camera2.interop.ExperimentalCamera2Interop::class)
    private fun bindCamera(pv: PreviewView) {
        val future=ProcessCameraProvider.getInstance(this)
        future.addListener({
            if(!cameraPage || preview!==pv) return@addListener
            try {
                provider=future.get()
                val pb=Preview.Builder()
                supportedFps(requestedFps)?.let { range ->
                    androidx.camera.camera2.interop.Camera2Interop.Extender(pb)
                        .setCaptureRequestOption(android.hardware.camera2.CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE,range)
                }
                androidx.camera.camera2.interop.Camera2Interop.Extender(pb).setSessionCaptureCallback(
                    object : android.hardware.camera2.CameraCaptureSession.CaptureCallback() {
                        override fun onCaptureCompleted(session: android.hardware.camera2.CameraCaptureSession,
                            request: android.hardware.camera2.CaptureRequest, result: android.hardware.camera2.TotalCaptureResult) {
                            exposureNs=result.get(android.hardware.camera2.CaptureResult.SENSOR_EXPOSURE_TIME)
                            focusState=result.get(android.hardware.camera2.CaptureResult.CONTROL_AF_STATE)
                        }
                    })
                val p=pb.build().also { it.setSurfaceProvider(pv.surfaceProvider) }
                exposureLocked=false; exposureNs=null; focusState=null
                val a=ImageAnalysis.Builder().setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
                frameSource?.stop()
                frameSource=CameraXFrameSource(a,analysis).also { source ->
                    source.start({ frame ->
                        val f=vision.analyze(frame)
                        runOnUiThread { if(cameraPage && preview===pv) onFrame(f) }
                    }, { error -> runOnUiThread {
                        if(cameraPage && preview===pv) status?.text="อ่านภาพไม่ได้ · ${error.message}"
                    } })
                }
                val v=if(rawVideo) VideoCapture.withOutput(Recorder.Builder().build()) else null
                val cp=provider!!
                val selector=cameraId?.let(CameraCatalog::selector) ?: if(front) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
                cp.unbindAll()
                if(v!=null) {
                    try { boundCamera=cp.bindToLifecycle(this,selector,p,a,v); video=v }
                    catch(e: Exception) { cp.unbindAll(); boundCamera=cp.bindToLifecycle(this,selector,p,a); video=null; toast("เครื่องนี้ไม่รองรับการบันทึกวิดีโอร่วมกับการวิเคราะห์") }
                } else { boundCamera=cp.bindToLifecycle(this,selector,p,a); video=null }
                vision.reset()
                if(prefs.getBoolean("phone_motion",true)) phoneMotion.start()
                if(quickPending) startQuickWhenReady(pv)
            } catch(e: Exception) { status?.text="เปิดกล้องไม่ได้ · ${e.message}" }
        },ContextCompat.getMainExecutor(this))
    }
    private fun startQuickWhenReady(pv: PreviewView) {
        quickPending=false
        quickJob?.cancel()
        quickJob=lifecycleScope.launch {
            val canUseAudio=granted(Manifest.permission.RECORD_AUDIO)
            var calibrating=false
            if(quickProfileAt==0L || System.nanoTime()-quickProfileAt>60_000_000_000L) audio.noiseProfile.reset()
            if(canUseAudio && !audio.noiseProfile.snapshot(System.nanoTime()).calibrated) {
                status?.text="ทดลองด่วน · วัดเสียงพื้นหลัง 8 วินาที กรุณายังไม่เขย่า"
                calibrating=audio.calibrate()
            }
            val stable=StableCupSuggestion()
            var acquired=false
            repeat(if(calibrating) 9 else 4) {
                delay(if(calibrating) 1000 else 300)
                if(!cameraPage || preview!==pv) return@launch
                if(!roiTouched && !acquired) {
                    val candidate=stable.observe(vision.suggestCup())
                    if(candidate!=null) { vision.select(candidate.x,candidate.y); acquired=true }
                }
            }
            if(!cameraPage || preview!==pv || armed || busy || waiting!=null) return@launch
            var id=prefs.getString("quick_session",null) ?: "quick-${UUID.randomUUID()}"
            var rows=withContext(Dispatchers.IO) { db.rounds().inSession(id) }
            if(rows.size>=10 || rows.any { it.featureVersion!=vision.featureVersion }) {
                id="quick-${UUID.randomUUID()}"; rows=emptyList()
            }
            if(!cameraPage || preview!==pv || armed || busy || waiting!=null) return@launch
            quickSession=id; quickRows=rows
            prefs.edit().putString("quick_session",id).apply()
            val calibrated=audio.noiseProfile.snapshot(System.nanoTime()).calibrated
            if(calibrating && calibrated) quickProfileAt=System.nanoTime()
            startSession(allowNoAudio=!canUseAudio || !calibrated)
            if(armed) status?.text="ทดลองด่วน · จัดแก้วในกรอบแล้วเริ่มเขย่า"
        }
    }
    private fun closeCamera() {
        quickJob?.cancel(); quickJob=null; quickPending=false
        quickProfileAt=0L
        armed=false; shaking=false
        recording?.stop(); recording=null
        audio.stop()
        phoneMotion.stop()
        frameSource?.stop(); frameSource=null
        provider?.unbindAll(); video=null; boundCamera=null; torch=false
        preview=null; overlay=null; graph=null
    }
    override fun onStop() {
        if(cameraPage) {
            val keepPreview=preview
            val keepOverlay=overlay
            val keepGraph=graph
            val interrupted=shaking
            closeCamera()
            preview=keepPreview
            overlay=keepOverlay
            graph=keepGraph
            if(interrupted) { shaking=false; waiting=null; machine.reset() }
            armed=false
        }
        super.onStop()
    }
    override fun onStart() {
        super.onStart()
        if(cameraPage && preview!=null) {
            bindCamera(preview!!)
            status?.text=if(waiting!=null) "รอบที่ล็อกแล้ว · กรอกผลจริง" else "กลับสู่กล้อง · เริ่มชุดทดลองใหม่"
        }
    }
    override fun onDestroy() { closeCamera(); analysis.shutdown(); models.values.forEach { it.close() }; db.close(); super.onDestroy() }
    private fun updateStrip() {
        roundStrip?.text="รอบ  "+(1..10).joinToString("  ") { i -> "$i${roundMarks[i-1]}" }
    }
    private fun showSpectrum(filtered: Boolean) {
        val panels=LinearLayout(this).apply {
            orientation=LinearLayout.VERTICAL
            addView(SpectrumView(this@MainActivity,audio,filtered),LinearLayout.LayoutParams(-1,dp(180)))
            addView(AudioDiagnosticsView(this@MainActivity,audio),LinearLayout.LayoutParams(-1,dp(110)))
        }
        android.app.AlertDialog.Builder(this).setTitle(if(filtered) "สเปกตรัมกรอง" else "สเปกตรัมดิบ")
            .setView(panels)
            .setNeutralButton(if(filtered) "ดูดิบ" else "ดูกรอง") { _,_ -> showSpectrum(!filtered) }
            .setPositiveButton("ปิด",null).show()
    }
    private fun calibrateNoise() {
        if(armed || shaking || waiting!=null) { toast("จบชุดทดลองก่อนสอบเทียบ"); return }
        if(!granted(Manifest.permission.RECORD_AUDIO)) { toast("ต้องอนุญาตไมโครโฟน"); return }
        android.app.AlertDialog.Builder(this).setTitle("สอบเทียบเสียงพื้นหลัง")
            .setMessage("วัดเสียงแวดล้อม 8 วินาที กรุณายังไม่เขย่าและหลีกเลี่ยงการบันทึกบทสนทนา")
            .setNegativeButton("ยกเลิก",null).setPositiveButton("เริ่มวัด") { _,_ ->
                if(!audio.calibrate()) toast("เปิดไมโครโฟนไม่ได้")
            }.show()
    }
    private fun startSession(allowNoAudio: Boolean=false) {
        if(armed || shaking || waiting!=null || busy) { toast("จบชุดทดลองปัจจุบันก่อน"); return }
        val profile=audio.noiseProfile.snapshot(System.nanoTime())
        if(profile.calibrating) { toast("รอสอบเทียบเสียงให้เสร็จ"); return }
        if(!allowNoAudio && !profile.calibrated && granted(Manifest.permission.RECORD_AUDIO)) {
            android.app.AlertDialog.Builder(this).setTitle("ยังไม่สอบเทียบเสียง")
                .setMessage("สอบเทียบก่อนเพื่อใช้เสียง หรือเริ่มโดยข้ามเสียง")
                .setNegativeButton("เริ่มโดยข้ามเสียง") { _,_ -> startSession(true) }
                .setPositiveButton("สอบเทียบ") { _,_ -> calibrateNoise() }.show()
            return
        }
        if(shaking || waiting!=null || busy) { toast("บันทึกผลรอบปัจจุบันก่อน"); return }
        machine.reset(); machine.move(RoundState.READY)
        session=if(quickMode) quickSession else UUID.randomUUID().toString()
        round=if(quickMode) (quickRows.maxOfOrNull { it.indexInSession } ?: 0)+1 else 1
        selected=quickMode && quickRows.any { it.selectedNumber!=null }
        stopAfterRound=quickMode
        roundMarks.fill("·")
        if(quickMode) quickRows.filter { it.indexInSession in 1..10 }.forEach {
            roundMarks[it.indexInSession-1]=if(it.selectedNumber!=null) "●" else "–"
        }
        updateStrip()
        armed=true; high=0
        useAudio=!allowNoAudio && granted(Manifest.permission.RECORD_AUDIO) && profile.calibrated
        if(useAudio) audio.start() else audio.stop()
        status?.text="รอบ $round/10 · รอเขย่า · เสียง ${if(audio.error==null && audio.sampleRate>0) "พร้อม" else "ไม่พร้อม"}"
        lastDistribution=null; lastDistributionNumber=null
        result?.text="รอข้อมูลก่อนเปิดแก้ว · แตะเพื่อคำนวณผลตอบแทน"
    }
    private fun onFrame(f: MotionFrame) {
        lastFrame=f
        if(priorFrameNs>0 && f.ns>priorFrameNs) {
            val fps=1e9/(f.ns-priorFrameNs)
            analysisFps=if(analysisFps==0.0) fps else .9*analysisFps+.1*fps
        }
        priorFrameNs=f.ns
        if(f.ns-lastUi>250000000L) {
            lastUi=f.ns
            val n=audio.noiseProfile.snapshot(f.ns)
            val visual=QualityRules.visual(f.brightness,f.sharpness,f.quality,f.cameraShift)
            val audioText=when {
                n.calibrating -> "สอบเทียบ ${(n.progress*100).toInt()}%"
                n.failure=="NO_SIGNAL" -> "ไมค์ไม่มีสัญญาณ · ลองสอบเทียบใหม่"
                n.failure!=null -> "สอบเทียบเสียงไม่สำเร็จ"
                !n.calibrated -> "เสียงยังไม่สอบเทียบ"
                n.grade==SignalGrade.POOR -> "เสียงพื้นหลังเปลี่ยนมาก"
                n.grade==SignalGrade.FAIR -> "เสียงพื้นหลังไม่นิ่ง"
                else -> "เสียงพื้นหลังพร้อม"
            }
            val snr=if(shaking) audio.noiseProfile.estimatedSnr(audio.level)?.let { " · SNR ~${"%.0f".format(it)} dB" } ?: "" else ""
            val mic=if(audio.sampleRate>0) " · ไมค์เปิด" else ""
            qualityLine?.text="$audioText$mic$snr · ภาพ ${if(visual=="OK") "พร้อม" else reasonText(visual)}"
            qualityLine?.setTextColor(if(n.grade==SignalGrade.GOOD && visual=="OK") mint else 0xffffc857.toInt())
            calibrateButton?.text=if(n.calibrating) "กำลังสอบเทียบ…" else "สอบเทียบเสียง 8 วิ"
        }
        overlay?.update(f)
        graph?.sample(f.speed,audio.level)
        if(!armed || busy || waiting!=null) return
        val now=f.ns
        if(f.speed>=1.0 && f.quality>.2) { high++; lastMotion=now } else high=0
        if(!shaking && high>=2) beginRound()
        if(shaking) {
            if(now-lastMotion>300000000L && machine.state==RoundState.SHAKING) machine.move(RoundState.SETTLING)
            else if(now-lastMotion<=300000000L && machine.state==RoundState.SETTLING) machine.move(RoundState.SHAKING)
            features.add(f)
            val elapsed=(now-started)/1e9
            status?.text="รอบ $round/$sessionTotal · กำลังเขย่า · ${"%.1f".format(elapsed)} วินาที · ${if(rawAudio||rawVideo) "บันทึกสื่อ" else "วิเคราะห์สด"}"
            if((now-lastMotion>1000000000L && elapsed>.4) || elapsed>20) lockRound()
        } else status?.text="รอบ $round/$sessionTotal · รอเขย่า · ${"%.1f".format(analysisFps)} FPS วิเคราะห์ · ${f.width}×${f.height} · ${"%.1f".format(f.processingMs)} ms" +
            (exposureNs?.let { " · แสง ${"%.1f".format(it/1e6)} ms" } ?: "") +
            (focusState?.let { state -> when(state) {
                android.hardware.camera2.CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED,
                android.hardware.camera2.CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED -> " · โฟกัสแล้ว"
                android.hardware.camera2.CaptureResult.CONTROL_AF_STATE_ACTIVE_SCAN,
                android.hardware.camera2.CaptureResult.CONTROL_AF_STATE_PASSIVE_SCAN -> " · กำลังโฟกัส"
                else -> ""
            } } ?: "")
    }
    private fun beginRound() {
        if(!armed || shaking || waiting!=null) return
        machine.move(RoundState.SHAKING)
        roundMarks[round-1]="▶"; updateStrip()
        shaking=true; started=System.nanoTime(); lastMotion=started; features=RoundFeatures()
        phoneMotion.begin()
        mediaPrefix=UUID.randomUUID().toString()
        val dir=File(filesDir,"media").apply { mkdirs() }
        if(useAudio && audio.sampleRate>0 && audio.error==null) {
            audio.begin(if(rawAudio) File(dir,"$mediaPrefix.pcm") else null)
            if(rawAudio) runCatching {
                File(dir,"$mediaPrefix.audio.json").writeText(JSONObject().apply {
                    put("sample_rate",audio.sampleRate); put("channels",1); put("format","PCM_S16LE")
                    put("start_host_ns",started)
                }.toString())
            }
        }
        if(rawVideo && video!=null) {
            try {
                recording=video!!.output.prepareRecording(this,FileOutputOptions.Builder(File(dir,"$mediaPrefix.mp4")).build())
                    .start(ContextCompat.getMainExecutor(this)) { event ->
                        if(event is androidx.camera.video.VideoRecordEvent.Finalize && event.hasError()) toast("บันทึกวิดีโอไม่สำเร็จ")
                    }
            } catch(e: Exception) { toast("เริ่มบันทึกวิดีโอไม่ได้") }
        }
    }
    private fun stopSession() {
        if(busy) return
        if(shaking) {
            stopAfterRound=true
            lockRound()
            return
        }
        val rec=waiting
        if(rec!=null) {
            android.app.AlertDialog.Builder(this).setTitle("จบชุดทดลอง")
                .setMessage("รอบนี้ยังไม่มีผลจริง บันทึกผลก่อน หรือจบโดยเก็บรอบที่ไม่สมบูรณ์")
                .setNegativeButton("กลับ",null).setNeutralButton("กรอกผลจริง") { _,_ -> stopAfterRound=true; truthDialog() }
                .setPositiveButton("จบโดยไม่กรอก") { _,_ ->
                    busy=true
                    lifecycleScope.launch {
                        try {
                            withContext(Dispatchers.IO) { db.rounds().update(rec.copy(status=rec.status+"_INCOMPLETE")) }
                            waiting=null; armed=false; audio.stop(keepCalibration=quickMode); machine.reset()
                            status?.text="จบชุด · รอบสุดท้ายไม่มีผลจริง"
                        } catch(e: Exception) { toast("บันทึกสถานะไม่ได้") } finally { busy=false }
                    }
                }.show()
            return
        }
        if(armed) {
            armed=false; stopAfterRound=false; audio.stop(); machine.reset()
            status?.text="จบชุดทดลองแล้ว"
        } else toast("ยังไม่มีชุดทดลองที่กำลังทำงาน")
    }
    private fun manualRound() {
        if(!armed || waiting!=null || busy) { toast("เริ่มชุดทดลองก่อน"); return }
        if(shaking) lockRound() else beginRound()
    }
    private fun reasonText(reason: String) = when(reason) {
        "TRACKING_LOST" -> "ติดตามกรอบไม่ได้"
        "LOW_LIGHT_OR_EXPOSURE" -> "แสงไม่เหมาะสม"
        "BLUR" -> "ภาพเบลอ"
        "CAMERA_MOTION", "PHONE_MOTION" -> "กล้องสั่น"
        "LOW_SIGNAL_QUALITY" -> "คุณภาพสัญญาณต่ำ"
        "MODEL_UNAVAILABLE" -> "ยังไม่มีโมเดลที่ผ่านการตรวจรับ"
        "SYNC_UNCERTAIN" -> "เวลาภาพและเสียงยังไม่แน่นอน"
        "NO_QUALIFIED_MODALITY" -> "ไม่มีโมเดลที่เหมาะกับสัญญาณ"
        "OUT_OF_DISTRIBUTION" -> "ข้อมูลอยู่นอกขอบเขตที่ทดสอบ"
        "SESSION_ALREADY_SELECTED" -> "เลือกครบหนึ่งรอบในชุดแล้ว"
        "BELOW_THRESHOLD" -> "ต่ำกว่าเกณฑ์ที่ตั้งไว้"
        else -> reason
    }
    private fun availableModels(): Set<String> {
        val candidate=models.values.firstOrNull { it.policyId==activePolicy && it.qualified && it.featureVersion==vision.featureVersion } ?: return emptySet()
        val required=candidate.requiredModalities
        if(required.isEmpty() || required.any { models[it]?.let { m ->
                !m.qualified || m.policyId!=activePolicy || m.requiredModalities!=required || m.featureVersion!=vision.featureVersion
            } != false }) return emptySet()
        return required
    }
    private fun lockRound() {
        if(!shaking || busy) return
        machine.move(RoundState.ANALYZING)
        shaking=false; armed=false; busy=true
        recording?.stop(); recording=null
        val stop=System.nanoTime()
        val a=audio.end()
        val vector=features.vector((stop-started)/1e9,a)
        val phone=phoneMotion.end()
        val visualReason=if(phone.excessive) "PHONE_MOTION" else features.visualReason()
        val visualGood=vector[0]>.4 && visualReason=="OK"
        val audioGood=a.quality.grade==SignalGrade.GOOD
        val sync=EventAlignment.estimate(features.samples(),a.levels)
        val mode=QualityRules.route(visualGood,audioGood,sync.usable,availableModels())
        val model=mode?.let { models[it] }
        val quality=visualGood && audioGood && sync.usable
        val inDomain=model?.inDomain(vector) ?: false
        val estimates=if(model!=null && inDomain) runCatching { model.infer(vector) }.getOrNull() else null
        val choice=Selection.choose(estimates.orEmpty(),model?.threshold?:1.0,selected,model!=null)
        val evaluated=choice ?: estimates?.maxByOrNull { it.hitProbability }
        lastDistribution=evaluated?.countProbabilities
        lastDistributionNumber=evaluated?.number
        val hypothesis=choice?.number ?: target
        val skipReason=when {
            choice!=null -> "SELECTED"
            model!=null && !inDomain -> "OUT_OF_DISTRIBUTION"
            model!=null && selected -> "SESSION_ALREADY_SELECTED"
            model!=null -> "BELOW_THRESHOLD"
            !visualGood && !audioGood -> "LOW_SIGNAL_QUALITY"
            models.isEmpty() -> "MODEL_UNAVAILABLE"
            !sync.usable && visualGood && audioGood -> "SYNC_UNCERTAIN"
            else -> "NO_QUALIFIED_MODALITY"
        }
        val env=JSONObject().apply {
            put("noise_category",noiseCategory); put("environment_id",environmentId)
            put("visual_good",visualGood); put("visual_reason",visualReason)
            put("audio_good",audioGood); put("audio_reason",a.quality.reason)
            put("audio_grade",a.quality.grade.name); put("noise_calibrated",a.quality.calibrated)
            put("estimated_snr",a.quality.snrDb?:JSONObject.NULL); put("audio_clipping",a.quality.clipping)
            put("noise_drift_db",a.quality.driftDb); put("noise_level",audio.noiseProfile.snapshot(stop).floor)
            put("lighting_quality",vector[5]); put("tracking_quality",vector[4])
            put("camera_motion",features.cameraMotion()); put("sharpness",vector[6])
            put("camera_width",lastFrame?.width?:0); put("camera_height",lastFrame?.height?:0)
            put("last_frame_processing_ms",lastFrame?.processingMs?:0.0)
            put("frame_timing",JSONObject(features.timing()))
            put("tracking_backend",vision.backend); put("flow_foreground_points",lastFrame?.foregroundPoints?:0)
            put("flow_background_points",lastFrame?.backgroundPoints?:0)
            put("camera_source",cameraLabel); put("camera_id",cameraId?:JSONObject.NULL)
            put("exposure_ns",exposureNs?:JSONObject.NULL); put("focus_state",focusState?:JSONObject.NULL)
            put("phone_accel_samples",phone.accelerationSamples); put("phone_gyro_samples",phone.gyroSamples)
            put("phone_accel_rms_m_s2",phone.accelerationRms); put("phone_gyro_rms_rad_s",phone.gyroRms)
            put("phone_linear_acceleration",phone.linearAcceleration)
            put("phone_first_host_ns",phone.firstHostNs?:JSONObject.NULL)
            put("phone_last_host_ns",phone.lastHostNs?:JSONObject.NULL)
            put("sync_ok",sync.usable); put("audio_video_offset_ms",sync.lagMs?:JSONObject.NULL)
            put("sync_correlation",sync.correlation?:JSONObject.NULL); put("sync_pairs",sync.pairs)
            put("raw_impacts",a.onsets); put("filtered_impacts",a.filteredOnsets)
            put("raw_impact_times_s",JSONArray(a.rawImpactTimes))
            put("filtered_impact_times_s",JSONArray(a.filteredImpactTimes))
            put("modality",mode?:JSONObject.NULL); put("skip_reason",skipReason)
        }
        env.put("model_runtime",model?.runtimeName?:JSONObject.NULL)
        val rec=RoundRecord(UUID.randomUUID().toString(),session,round,started,stop,System.nanoTime(),
            featuresJson=JSONArray(vector.toList()).toString(),featureVersion=vision.featureVersion,selectedNumber=choice?.number,
            hypothesisNumber=hypothesis,probability=choice?.hitProbability,
            countProbJson=choice?.let { JSONArray(it.countProbabilities.toList()).toString() },
            modelVersion=model?.version ?: "none",qualityOk=quality,
            status=skipReason,mediaPrefix=mediaPrefix,environmentJson=env.toString())
        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) { db.rounds().insert(rec) }
                machine.move(RoundState.RESULT_READY)
                machine.move(RoundState.AWAITING_GROUND_TRUTH)
                waiting=rec
                roundMarks[round-1]=if(choice!=null) "●" else "–"; updateStrip()
                if(choice!=null) selected=true
                status?.text="รอบ $round/$sessionTotal · ล็อกคำประเมินแล้ว เปิดแก้วและกรอกผลจริง"
                if(quickMode) window.decorView.performHapticFeedback(android.view.HapticFeedbackConstants.CONFIRM)
                val detail=estimates?.joinToString("  ") { "${it.number} ${DiceMath.percent(it.hitProbability)}" }
                result?.text=(if(choice!=null) "ประเมินเลข ${choice.number} · ${DiceMath.percent(choice.hitProbability)} (ทดลอง)"
                    else "ข้ามรอบ · ${reasonText(skipReason)}") +
                    (detail?.let { "\n$it" } ?: "\nเลขทดลอง $target · พื้นฐาน ${DiceMath.percent(91.0/216)} เมื่อยุติธรรมและเป็นอิสระ")
            } catch(e: Exception) { machine.reset(); toast("บันทึกไม่ได้ · เริ่มชุดใหม่"); status?.text="บันทึกไม่สำเร็จ" }
            finally { busy=false }
        }
    }
    private fun truthDialog() {
        val rec=waiting ?: run { toast("รอให้ล็อกคำประเมินก่อน"); return }
        val box=LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setPadding(dp(16),0,dp(16),0) }
        val spinners=(1..3).map { i ->
            box.addView(label("ลูกที่ $i",14))
            Spinner(this).also { it.adapter=ArrayAdapter(this,android.R.layout.simple_spinner_dropdown_item,(1..6).map(Int::toString)); box.addView(it) }
        }
        android.app.AlertDialog.Builder(this).setTitle("ยืนยันแต้มหลังเปิดแก้ว").setView(box)
            .setNeutralButton("ถ่ายภาพผลจริง") { _,_ -> captureTruth(rec) }
            .setNegativeButton("ยกเลิก",null).setPositiveButton("บันทึก") { _,_ ->
                val dice=spinners.map { it.selectedItemPosition+1 }
                val updated=rec.copy(truthJson=JSONArray(dice).toString(),revealedNs=System.nanoTime(),status=rec.status+"_COMPLETE")
                busy=true
                lifecycleScope.launch {
                    try {
                        withContext(Dispatchers.IO) { db.rounds().update(updated) }
                        machine.move(RoundState.COMPLETED)
                        waiting=null
                        val hit=dice.contains(rec.hypothesisNumber)
                        result?.text="ผลจริง ${dice.joinToString(" · ")} · ${if(hit) "เลขทดลองถูก" else "เลขทดลองไม่ถูก"}"
                        if(round>=10 || stopAfterRound) {
                            armed=false; audio.stop(keepCalibration=quickMode); stopAfterRound=false
                            status?.text="${if(round>=10) "ครบ 10 รอบ" else "จบชุดแล้ว"} · ${if(selected) "เลือก 1 รอบ" else "ข้ามทั้งชุด"}"
                        }
                        else {
                            machine.move(RoundState.READY); round++; armed=true; high=0
                            if(useAudio && granted(Manifest.permission.RECORD_AUDIO) && audio.sampleRate==0 &&
                                audio.noiseProfile.snapshot(System.nanoTime()).calibrated) audio.start()
                            status?.text="รอบ $round/10 · รอเขย่า"
                        }
                    } catch(e: Exception) { toast("บันทึกผลจริงไม่ได้") } finally { busy=false }
                }
            }.show()
    }
    private fun captureTruth(rec: RoundRecord) {
        val bitmap=preview?.bitmap
        val prefix=rec.mediaPrefix
        if(bitmap==null || prefix==null) { toast("ถ่ายภาพไม่ได้"); truthDialog(); return }
        lifecycleScope.launch {
            val ok=withContext(Dispatchers.IO) {
                runCatching {
                    val dir=File(filesDir,"media").apply { mkdirs() }
                    File(dir,"$prefix.truth.jpg").outputStream().use {
                        bitmap.compress(android.graphics.Bitmap.CompressFormat.JPEG,90,it)
                    }
                }.getOrDefault(false)
            }
            bitmap.recycle()
            toast(if(ok) "เก็บภาพผลจริงแล้ว กรุณายืนยันแต้ม" else "เก็บภาพไม่ได้")
            truthDialog()
        }
    }
    private fun settings() {
        val items=arrayOf("เก็บเสียงดิบ PCM (48 kHz หรืออัตราที่เครื่องรายงาน)","เก็บวิดีโอแต่ละรอบ","นำเข้าโมเดล JSON / LiteRT ZIP","เครื่องคำนวณผลตอบแทน","เลือกเลขทดลองเริ่มต้น","สภาพแวดล้อมการทดลอง","ใช้เซนเซอร์การเคลื่อนไหวโทรศัพท์","ใช้ OpenCV optical flow")
        val checks=booleanArrayOf(rawAudio,rawVideo,false,false,false,false,prefs.getBoolean("phone_motion",true),prefs.getBoolean("opencv",true))
        android.app.AlertDialog.Builder(this).setTitle("ตั้งค่าการทดลอง")
            .setMultiChoiceItems(items,checks) { dialog,which,checked ->
                when(which) {
                    0 -> { rawAudio=checked; prefs.edit().putBoolean("audio",checked).apply() }
                    1 -> { rawVideo=checked; prefs.edit().putBoolean("video",checked).apply() }
                    2 -> { dialog.dismiss(); openModel.launch(arrayOf("application/json","text/plain","application/octet-stream","application/zip")) }
                    3 -> { dialog.dismiss(); calculator() }
                    5 -> { dialog.dismiss(); environmentSettings() }
                    6 -> { prefs.edit().putBoolean("phone_motion",checked).apply()
                        if(cameraPage && !armed && !shaking) { if(checked) phoneMotion.start() else phoneMotion.stop() }
                    }
                    7 -> {
                        if(!cameraPage) {
                            prefs.edit().putBoolean("opencv",checked).apply(); vision=VisionTracker(checked)
                            if(checked && !OpticalFlow.available) toast("OpenCV เริ่มไม่ได้ · ใช้ตัวติดตามเดิม")
                        }
                    }
                    4 -> {
                        dialog.dismiss()
                        android.app.AlertDialog.Builder(this).setTitle("เลขทดลองเริ่มต้น")
                            .setSingleChoiceItems((1..6).map(Int::toString).toTypedArray(),target-1) { d,i ->
                                target=i+1; prefs.edit().putInt("target",target).apply(); d.dismiss()
                            }.setNegativeButton("ยกเลิก",null).show()
                    }
                }
            }.setPositiveButton("เสร็จ",null).show()
    }
    private fun environmentSettings() {
        val categories=arrayOf("เงียบ","ปานกลาง","ดัง","เพลง","คนพูด","หลายแหล่ง","unlabelled")
        val keys=arrayOf("quiet","moderate","loud","music","speech","mixed","unlabelled")
        var chosen=keys.indexOf(noiseCategory).coerceAtLeast(0)
        android.app.AlertDialog.Builder(this).setTitle("ประเภทเสียงแวดล้อม")
            .setSingleChoiceItems(categories,chosen) { _,i -> chosen=i }
            .setNegativeButton("ยกเลิก",null).setPositiveButton("ถัดไป") { _,_ ->
                val id=EditText(this).apply { hint="รหัสสถานที่ เช่น venue-01"; setText(environmentId) }
                android.app.AlertDialog.Builder(this).setTitle("รหัสสภาพแวดล้อม").setView(id)
                    .setNegativeButton("ยกเลิก",null).setPositiveButton("บันทึก") { _,_ ->
                        noiseCategory=keys[chosen]; environmentId=id.text.toString().trim().ifBlank { "unlabelled" }
                        prefs.edit().putString("noise_category",noiseCategory).putString("environment_id",environmentId).apply()
                    }.show()
            }.show()
    }
    private val openModel=registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if(uri!=null) {
            runCatching {
                val bytes=contentResolver.openInputStream(uri)!!.use { ModelPackage.readLimited(it) }
                val pack=if(bytes.size>=4 && bytes[0]==0x50.toByte() && bytes[1]==0x4b.toByte()) ModelPackage.unzip(bytes) else null
                val text=(pack?.get("model.json")?:bytes).toString(Charsets.UTF_8)
                val parsed=CountModel.parse(text)
                if(pack!=null) parsed.attachLite(pack.getValue("model.tflite"),pack.getValue("golden.json").toString(Charsets.UTF_8))
                val binary=File(filesDir,"model-${parsed.modality}.tflite")
                val golden=File(filesDir,"model-${parsed.modality}.golden.json")
                if(pack!=null) {
                    binary.writeBytes(pack.getValue("model.tflite")); golden.writeBytes(pack.getValue("golden.json"))
                } else { binary.delete(); golden.delete() }
                File(filesDir,"model-${parsed.modality}.json").writeText(text); models.put(parsed.modality,parsed)?.close()
                activePolicy=parsed.policyId; prefs.edit().putString("active_policy",activePolicy).apply()
            }.onSuccess { toast("นำเข้าโมเดลแล้ว · ใช้เพื่อการทดลอง"); if(!cameraPage) home() }
                .onFailure { toast("ไฟล์โมเดลไม่ตรงรูปแบบ") }
        }
    }
    private fun calculator(modelProbabilities: DoubleArray?=null) {
        val box=LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setPadding(dp(16),0,dp(16),0) }
        val inputs=listOf("สุทธิเมื่อไม่ถูก","สุทธิเมื่อถูก 1 ลูก","สุทธิเมื่อถูก 2 ลูก","สุทธิเมื่อถูก 3 ลูก","ค่าธรรมเนียม")
            .mapIndexed { i,s ->
                box.addView(label(s,14))
                EditText(this).apply {
                    inputType=android.text.InputType.TYPE_CLASS_NUMBER or android.text.InputType.TYPE_NUMBER_FLAG_DECIMAL or android.text.InputType.TYPE_NUMBER_FLAG_SIGNED
                    setText(if(i==0) "-100" else if(i==4) "0" else "100"); box.addView(this)
                }
            }
        android.app.AlertDialog.Builder(this).setTitle("ค่าคาดหวังตามกติกา")
            .setView(ScrollView(this).apply { addView(box) }).setNegativeButton("ปิด",null)
            .setPositiveButton("คำนวณ") { _,_ ->
                val values=inputs.map { it.text.toString().toDoubleOrNull() }
                if(values.any { it==null || !it.isFinite() }) { toast("กรอกตัวเลขให้ครบ"); return@setPositiveButton }
                val v=values.map { it!! }.toDoubleArray()
                val ev=DiceMath.ev(modelProbabilities ?: DiceMath.distribution(),v.copyOfRange(0,4),v[4])
                val breakEven=if(v[1]==v[2] && v[2]==v[3] && v[1]>v[0]) (v[4]-v[0])/(v[1]-v[0]) else null
                val point=breakEven?.let { DiceMath.percent(it) } ?: "ขึ้นกับสัดส่วนผลทั้ง 4 แบบ"
                val source=if(modelProbabilities==null) "สมมติลูกเต๋ายุติธรรมและเป็นอิสระ"
                    else "เลข $lastDistributionNumber · โมเดลทดลองยังต้องทดสอบอิสระ"
                android.app.AlertDialog.Builder(this).setTitle(if(modelProbabilities==null) "ผลตามโอกาสพื้นฐาน" else "ผลตามโมเดลทดลอง")
                    .setMessage("ค่าคาดหวังสุทธิ %.2f หน่วย\n$source\nจุดคุ้มทุน $point".format(ev))
                    .setPositiveButton("ปิด",null).show()
            }.show()
    }
    private fun statistics() {
        lifecycleScope.launch {
            val records=withContext(Dispatchers.IO) { db.rounds().all() }
            val real=records.filter { !it.demo && it.truthJson!=null }
            val chosen=real.filter { it.selectedNumber!=null }
            fun hit(r: RoundRecord): Boolean {
                val a=JSONArray(r.truthJson!!)
                return (0 until a.length()).any { a.getInt(it)==r.hypothesisNumber }
            }
            val hits=chosen.count(::hit)
            val interval=DiceMath.wilson(hits,chosen.size)
            val root=column()
            root.addView(label("สถิติการทดลอง",24,mint))
            root.addView(label("รอบจริงที่มีผล ${real.size} · ชุด ${real.map { it.session }.distinct().size}",16))
            root.addView(label("เลือก ${chosen.size} · ข้าม ${real.size-chosen.size} · ยังไม่ครบ ${records.count { !it.demo && it.truthJson==null }}",16))
            root.addView(label("Coverage ${if(real.isEmpty()) "—" else DiceMath.percent(chosen.size.toDouble()/real.size)}",16))
            root.addView(label("ถูกในรอบที่เลือก $hits / ${chosen.size}  ·  ${if(chosen.isEmpty()) "—" else DiceMath.percent(hits.toDouble()/chosen.size)}",17))
            root.addView(label("Wilson 95%  ${interval?.let { DiceMath.percent(it.first)+" – "+DiceMath.percent(it.second) }?: "—"}",15,muted))
            root.addView(label("โอกาสพื้นฐาน 42.13% · ช่วงนี้สมมติรอบเป็นอิสระ",14,muted))
            root.addView(label("ข้อมูลสาธิต ${records.count { it.demo }} รอบ ไม่นับในสถิติ",14,muted))
            root.addView(button("จัดการชุดและแก้ผลจริง") { manageSessions(records) })
            root.addView(button("ส่งออก JSONL สำหรับฝึกโมเดล") { exportJson.launch("dice-rounds.jsonl") })
            root.addView(button("ส่งออก CSV") { exportCsv.launch("dice-rounds.csv") })
            root.addView(button("ส่งออกชุดข้อมูลพร้อมไฟล์สื่อ ZIP") { exportZip.launch("dice-research.zip") })
            root.addView(button("ส่งออกรายงาน PDF") { exportPdf.launch("dice-report.pdf") })
            root.addView(button("ลบข้อมูลทดลองทั้งหมด") {
                android.app.AlertDialog.Builder(this@MainActivity).setTitle("ลบข้อมูลทั้งหมด?")
                    .setMessage("รวมไฟล์ภาพและเสียงในแอป การลบย้อนกลับไม่ได้")
                    .setNegativeButton("ยกเลิก",null).setPositiveButton("ลบ") { _,_ ->
                        lifecycleScope.launch {
                            withContext(Dispatchers.IO) { db.rounds().clear(); File(filesDir,"media").deleteRecursively() }
                            home()
                        }
                    }.show()
            })
            root.addView(button("กลับ") { home() })
            setContentView(ScrollView(this@MainActivity).apply { addView(root) })
        }
    }
    private fun manageSessions(records: List<RoundRecord>) {
        val groups=records.groupBy { it.session }.entries.toList()
        if(groups.isEmpty()) { toast("ยังไม่มีชุดทดลอง"); return }
        val labels=groups.map { (id,rows) -> "${id.take(8)} · ${rows.size} รอบ" }.toTypedArray()
        android.app.AlertDialog.Builder(this).setTitle("เลือกชุดทดลอง")
            .setItems(labels) { _,i -> manageSession(groups[i].key,groups[i].value) }
            .setNegativeButton("ปิด",null).show()
    }
    private fun manageSession(id: String, rows: List<RoundRecord>) {
        val completed=rows.filter { !it.demo }.sortedBy { it.indexInSession }
        val labels=completed.map { "รอบ ${it.indexInSession} · ${it.truthJson ?: "ยังไม่มีผลจริง"}" }.toTypedArray()
        android.app.AlertDialog.Builder(this).setTitle("ชุด ${id.take(8)}")
            .setItems(labels) { _,i ->
                if(completed[i].truthJson==null) labelIncomplete(completed[i]) else correctTruth(completed[i])
            }
            .setNegativeButton("กลับ",null)
            .setPositiveButton("ลบชุด") { _,_ ->
                android.app.AlertDialog.Builder(this).setTitle("ลบชุดนี้?")
                    .setMessage("รวมผลและสื่อของชุดที่เลือก การลบย้อนกลับไม่ได้")
                    .setNegativeButton("ยกเลิก",null).setPositiveButton("ลบ") { _,_ ->
                        lifecycleScope.launch {
                            try {
                                withContext(Dispatchers.IO) {
                                    db.rounds().deleteSession(id)
                                    val prefixes=rows.mapNotNull { it.mediaPrefix }.toSet()
                                    File(filesDir,"media").listFiles()?.filter { f ->
                                        prefixes.any { f.name.startsWith(it+".") }
                                    }?.forEach { it.delete() }
                                }
                                statistics()
                            } catch(e: Exception) { toast("ลบชุดไม่ได้") }
                        }
                    }.show()
            }.show()
    }
    private fun labelIncomplete(rec: RoundRecord) {
        val box=LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setPadding(dp(16),0,dp(16),0) }
        val inputs=(1..3).map { i ->
            box.addView(label("ลูกที่ $i",14))
            Spinner(this).also {
                it.adapter=ArrayAdapter(this,android.R.layout.simple_spinner_dropdown_item,(1..6).map(Int::toString))
                box.addView(it)
            }
        }
        android.app.AlertDialog.Builder(this).setTitle("เพิ่มผลจริง · รอบ ${rec.indexInSession}")
            .setMessage("กรอกเฉพาะเมื่อทราบแต้มจริงของรอบนี้") .setView(box)
            .setNegativeButton("ยกเลิก",null).setPositiveButton("บันทึก") { _,_ ->
                val env=JSONObject(rec.environmentJson).put("label_source","manual_late")
                val updated=rec.copy(truthJson=JSONArray(inputs.map { it.selectedItemPosition+1 }).toString(),
                    revealedNs=System.nanoTime(),status=rec.status+"_COMPLETE_LATE",environmentJson=env.toString())
                lifecycleScope.launch {
                    try { withContext(Dispatchers.IO) { db.rounds().update(updated) }; statistics() }
                    catch(e: Exception) { toast("บันทึกผลจริงไม่ได้") }
                }
            }.show()
    }
    private fun correctTruth(rec: RoundRecord) {
        val old=JSONArray(rec.truthJson ?: return)
        val env=JSONObject(rec.environmentJson)
        val auto=env.optString("label_source")=="auto_pips"
        val box=LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setPadding(dp(16),0,dp(16),0) }
        val inputs=(0..2).map { i ->
            box.addView(label("ลูกที่ ${i+1}",14))
            Spinner(this).also {
                it.adapter=ArrayAdapter(this,android.R.layout.simple_spinner_dropdown_item,(1..6).map(Int::toString))
                it.setSelection((old.optInt(i,1)-1).coerceIn(0,5)); box.addView(it)
            }
        }
        android.app.AlertDialog.Builder(this).setTitle("ตรวจผลจริง · รอบ ${rec.indexInSession}").setView(box)
            .setMessage(if(auto) "ตรวจแต้มกับลูกเต๋าจริงหรือหลักฐานอิสระก่อนยืนยัน ระบบจะเก็บประวัติหากแก้ค่า"
                else "ระบบเก็บค่าเดิมและเวลาแก้ไข คำประเมินเดิมจะคงอยู่")
            .setNegativeButton("ยกเลิก",null).setPositiveButton(if(auto) "ยืนยันจากที่เห็นจริง" else "บันทึกการแก้ไข") { _,_ ->
                val newTruth=JSONArray(inputs.map { it.selectedItemPosition+1 })
                val audit=JSONArray(rec.auditJson)
                val unchanged=(0 until old.length()).all { old.optInt(it)==newTruth.optInt(it) }
                if(auto) {
                    env.put("original_label_source","auto_pips")
                    env.put("label_source","manual_verified")
                    env.put("verified_at_epoch_ms",System.currentTimeMillis())
                }
                if(!auto || !unchanged) {
                    audit.put(JSONObject().apply {
                        put("at_epoch_ms",System.currentTimeMillis()); put("previous_truth",old); put("new_truth",newTruth)
                    })
                }
                lifecycleScope.launch {
                    try {
                        withContext(Dispatchers.IO) { db.rounds().update(rec.copy(truthJson=newTruth.toString(),auditJson=audit.toString(),environmentJson=env.toString())) }
                        toast("บันทึกผลตรวจแล้ว"); statistics()
                    } catch(e: Exception) { toast("บันทึกการแก้ไขไม่ได้") }
                }
            }.show()
    }
    private fun recordJson(r: RoundRecord): JSONObject = JSONObject().apply {
        put("id",r.id); put("session_id",r.session); put("round",r.indexInSession)
        put("started_ns",r.startedNs); put("stopped_ns",r.stoppedNs); put("locked_ns",r.lockedNs)
        put("revealed_ns",r.revealedNs?:JSONObject.NULL); put("feature_version",r.featureVersion)
        put("features",JSONArray(r.featuresJson)); put("hypothesis_number",r.hypothesisNumber)
        put("selected_number",r.selectedNumber?:JSONObject.NULL); put("probability",r.probability?:JSONObject.NULL)
        put("count_probabilities",r.countProbJson?.let { JSONArray(it) }?:JSONObject.NULL)
        put("model_version",r.modelVersion); put("quality_ok",r.qualityOk); put("status",r.status)
        put("truth",r.truthJson?.let { JSONArray(it) }?:JSONObject.NULL); put("demo",r.demo)
        put("media_prefix",r.mediaPrefix?:JSONObject.NULL)
        put("environment",JSONObject(r.environmentJson)); put("truth_audit",JSONArray(r.auditJson))
    }
    private val exportJson=registerForActivityResult(ActivityResultContracts.CreateDocument("application/x-ndjson")) { uri ->
        if(uri!=null) lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val records=db.rounds().all()
                    contentResolver.openOutputStream(uri)!!.bufferedWriter().use { out ->
                        records.forEach { out.write(recordJson(it).toString()); out.newLine() }
                    }
                }
                toast("ส่งออก JSONL แล้ว")
            } catch(e: Exception) { toast("ส่งออกไม่สำเร็จ") }
        }
    }
    private val exportCsv=registerForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
        if(uri!=null) lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val records=db.rounds().all()
                    contentResolver.openOutputStream(uri)!!.bufferedWriter().use { out ->
                        out.write("session,round,hypothesis,selected,probability,truth_1,truth_2,truth_3,demo,status\n")
                        records.forEach { r ->
                            val t=r.truthJson?.let { JSONArray(it) }
                            out.write(listOf(r.session,r.indexInSession,r.hypothesisNumber,r.selectedNumber?:"",r.probability?:"",
                                t?.optInt(0)?:"",t?.optInt(1)?:"",t?.optInt(2)?:"",r.demo,r.status).joinToString(",")+"\n")
                        }
                    }
                }
                toast("ส่งออก CSV แล้ว")
            } catch(e: Exception) { toast("ส่งออกไม่สำเร็จ") }
        }
    }
    private val exportZip=registerForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        if(uri!=null) lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val records=db.rounds().all()
                    java.util.zip.ZipOutputStream(contentResolver.openOutputStream(uri)!!).use { zip ->
                        zip.putNextEntry(java.util.zip.ZipEntry("rounds.jsonl"))
                        zip.write(records.joinToString("\n") { recordJson(it).toString() }.toByteArray())
                        zip.closeEntry()
                        val prefixes=records.mapNotNull { it.mediaPrefix }.toSet()
                        File(filesDir,"media").listFiles()?.filter { f -> prefixes.any { f.name.startsWith(it+".") } }?.forEach { f ->
                            zip.putNextEntry(java.util.zip.ZipEntry("media/"+f.name))
                            f.inputStream().use { it.copyTo(zip) }; zip.closeEntry()
                        }
                    }
                }
                toast("ส่งออกชุดข้อมูลแล้ว")
            } catch(e: Exception) { toast("ส่งออก ZIP ไม่สำเร็จ") }
        }
    }
    private val exportPdf=registerForActivityResult(ActivityResultContracts.CreateDocument("application/pdf")) { uri ->
        if(uri!=null) lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val records=db.rounds().all().filter { !it.demo && it.truthJson!=null }
                    val chosen=records.filter { it.selectedNumber!=null }
                    val hits=chosen.count { r ->
                        val t=JSONArray(r.truthJson!!); (0 until t.length()).any { t.getInt(it)==r.hypothesisNumber }
                    }
                    val pdf=android.graphics.pdf.PdfDocument()
                    try {
                        val page=pdf.startPage(android.graphics.pdf.PdfDocument.PageInfo.Builder(595,842,1).create())
                        val paint=Paint(Paint.ANTI_ALIAS_FLAG).apply { color=Color.BLACK; textSize=16f }
                        val lines=listOf("Dice Lab Research - Experimental Report",
                            "Date: "+java.util.Date(), "Complete real rounds: ${records.size}",
                            "Sessions: ${records.map { it.session }.distinct().size}",
                            "Selected: ${chosen.size}", "Correct selected: $hits",
                            "Selective accuracy: "+(if(chosen.isEmpty()) "N/A" else DiceMath.percent(hits.toDouble()/chosen.size)),
                            "Baseline (one number, 3 fair independent dice): 42.13%",
                            "Wilson intervals assume independent rounds.",
                            "No verified performance is implied by simulations.")
                        lines.forEachIndexed { i,line -> page.canvas.drawText(line,35f,55f+30*i,paint) }
                        pdf.finishPage(page)
                        contentResolver.openOutputStream(uri)!!.use { pdf.writeTo(it) }
                    } finally { pdf.close() }
                }
                toast("ส่งออกรายงานแล้ว")
            } catch(e: Exception) { toast("ส่งออกรายงานไม่สำเร็จ") }
        }
    }
    private fun demo() {
        val root=column()
        root.addView(label("DEMO · ข้อมูลสังเคราะห์",23,0xffffc857.toInt()))
        root.addView(label("ใช้ตรวจสอบหน้าจอและการส่งออกเท่านั้น ข้อมูลสาธิตจะไม่รวมในสถิติจริง",16))
        root.addView(button("สร้างชุดสาธิต 10 รอบ") {
            lifecycleScope.launch {
                val id=UUID.randomUUID().toString()
                val rng=java.util.Random(42)
                withContext(Dispatchers.IO) {
                    repeat(10) { i ->
                        val now=System.nanoTime()
                        val dice=List(3) { rng.nextInt(6)+1 }
                        val vector=DoubleArray(Features.names.size) { rng.nextDouble() }.also { it[0]=2.0 }
                        db.rounds().insert(RoundRecord(UUID.randomUUID().toString(),id,i+1,now,now+1,now+2,
                            revealedNs=now+3,featuresJson=JSONArray(vector.toList()).toString(),
                            hypothesisNumber=4,qualityOk=true,status="SKIP_COMPLETE",truthJson=JSONArray(dice).toString(),demo=true))
                    }
                }
                toast("สร้างข้อมูลสาธิตแล้ว"); statistics()
            }
        })
        root.addView(button("กลับ") { home() })
        setContentView(root)
    }

    private inner class RoiView : View(this@MainActivity) {
        private val paint=Paint(Paint.ANTI_ALIAS_FLAG)
        private var aspect=.75f
        fun update(f: MotionFrame) { aspect=f.aspect; invalidate() }
        private fun bounds(): FloatArray {
            val w=max(width.toFloat(),height*aspect)
            val h=w/aspect
            return floatArrayOf((width-w)/2,(height-h)/2,w,h)
        }
        override fun onDraw(c: Canvas) {
            val b=bounds(); val cx=if(front) 1-vision.centerX else vision.centerX
            val x=b[0]+cx*b[2]; val y=b[1]+vision.centerY*b[3]
            paint.color=mint; paint.style=Paint.Style.STROKE; paint.strokeWidth=dp(2).toFloat()
            c.drawRoundRect(x-b[2]*.11f,y-b[3]*.11f,x+b[2]*.11f,y+b[3]*.11f,dp(8).toFloat(),dp(8).toFloat(),paint)
            paint.style=Paint.Style.FILL; paint.textSize=dp(12).toFloat()
            c.drawText("จุดติดตาม · แตะที่แก้ว",dp(8).toFloat(),dp(20).toFloat(),paint)
        }
        override fun onTouchEvent(e: MotionEvent): Boolean {
            if(e.action==MotionEvent.ACTION_DOWN) {
                if(shaking || waiting!=null) return true
                val b=bounds()
                val x=(e.x-b[0])/b[2]
                roiTouched=true
                vision.select(if(front) 1-x else x,(e.y-b[1])/b[3])
                preview?.let { pv ->
                    val point=pv.meteringPointFactory.createPoint(e.x,e.y)
                    runCatching { boundCamera?.cameraControl?.startFocusAndMetering(
                        androidx.camera.core.FocusMeteringAction.Builder(point).build()) }
                }
                invalidate(); return true
            }
            return true
        }
    }
    private inner class SignalView : View(this@MainActivity) {
        private val p=Paint(Paint.ANTI_ALIAS_FLAG)
        private val motion=ArrayDeque<Double>()
        private val sound=ArrayDeque<Double>()
        fun sample(m: Double,a: Double) {
            motion.addLast(m); sound.addLast(a)
            if(motion.size>100) { motion.removeFirst(); sound.removeFirst() }
            invalidate()
        }
        override fun onDraw(c: Canvas) {
            p.color=0xff183542.toInt(); c.drawRoundRect(0f,0f,width.toFloat(),height.toFloat(),dp(8).toFloat(),dp(8).toFloat(),p)
            p.textSize=dp(11).toFloat(); p.color=muted
            c.drawText("การเคลื่อนไหว / ระดับเสียง RMS",dp(8).toFloat(),dp(14).toFloat(),p)
            fun line(values: ArrayDeque<Double>,color: Int,scale: Double) {
                if(values.size<2) return
                p.color=color; p.strokeWidth=dp(1).toFloat()
                val list=values.toList()
                for(i in 1 until list.size) {
                    val x=(i-1)*width/100f; val xx=i*width/100f
                    fun y(v: Double)=(height-dp(5)-(v*scale).coerceIn(0.0,1.0)*(height-dp(23))).toFloat()
                    c.drawLine(x,y(list[i-1]),xx,y(list[i]),p)
                }
            }
            line(motion,mint,.2); line(sound,0xffffc857.toInt(),3.0)
        }
    }
}
