package th.dicelab.research

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Canvas
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.os.Bundle
import android.view.WindowManager
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.widget.*
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.AspectRatio
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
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

/** Guided continuous experiment. The camera stays open while the activity is visible.
 * Only a stable closed-lid observation can trigger inference; visible pips are used
 * solely for post-lock labels.
 */
class CycleActivity: ComponentActivity() {
    private val mint=0xff65d8bc.toInt()
    private val navy=0xff102332.toInt()
    private val pale=0xffe9f1ec.toInt()
    private val muted=0xffa7c6cb.toInt()
    private val cycle=CycleVision()
    private val autoRoi=AutoCycleRoi(cycle)
    private val protocol=CycleProtocol()
    private val vision=VisionTracker()
    private val audio=AudioEngine()
    private val phone by lazy { PhoneMotion(this) }
    private val executor=Executors.newSingleThreadExecutor()
    private var source: FrameSource?=null
    private var provider: ProcessCameraProvider?=null
    private lateinit var db: LabDatabase
    private lateinit var preview: PreviewView
    private lateinit var overlay: RoiOverlay
    private lateinit var status: TextView
    private lateinit var result: TextView
    private lateinit var startButton: Button
    private lateinit var captureButton: Button
    private lateinit var autoButton: Button
    private var aspect=.75f
    @Volatile private var running=false
    private var shaking=false
    private var busy=false
    private var visible=false
    private var audioEnabled=false
    private var permissionRequested=false
    private var started=0L
    private var features=RoundFeatures()
    private var pending: RoundRecord?=null
    private var session=""
    private var round=1
    private var selected=false
    private var initJob: Job?=null
    private val models=mutableMapOf<String,CountModel>()
    private var policy=""
    private val prefs by lazy { getSharedPreferences("settings",MODE_PRIVATE) }
    private val permissions=registerForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        if(granted(Manifest.permission.CAMERA) && visible) bind()
        else message("ต้องอนุญาตกล้องเพื่อเริ่ม")
    }
    private fun granted(p: String)=ContextCompat.checkSelfPermission(this,p)==PackageManager.PERMISSION_GRANTED
    private fun message(s: String) { status.text=s }
    private fun dp(n: Int)=(n*resources.displayMetrics.density+.5f).toInt()
    private fun text(s: String,size: Int,color: Int)=TextView(this).apply {
        text=s; textSize=size.toFloat(); setTextColor(color); setPadding(dp(4),dp(3),dp(4),dp(3))
    }
    private fun button(s: String, action: ()->Unit)=Button(this).apply {
        text=s; isAllCaps=false; textSize=13f; setTextColor(navy)
        backgroundTintList=android.content.res.ColorStateList.valueOf(mint)
        setOnClickListener { action() }
    }
    private fun row(vararg views: View)=LinearLayout(this).apply {
        orientation=LinearLayout.HORIZONTAL
        views.forEach { addView(it,LinearLayout.LayoutParams(0,dp(48),1f)) }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        db=Room.databaseBuilder(applicationContext,LabDatabase::class.java,"dice-research.db")
            .addMigrations(MIGRATION_1_2,MIGRATION_2_3).build()
        policy=prefs.getString("active_policy","") ?: ""
        listOf("model.json","model-fusion.json","model-image_only.json","model-audio_only.json").forEach { name ->
            runCatching { File(filesDir,name).takeIf { it.exists() }?.let { file ->
                val model=CountModel.parse(file.readText())
                if(model.featureVersion==Features.CYCLE_VERSION) {
                    val bin=File(filesDir,"model-${model.modality}.tflite")
                    val golden=File(filesDir,"model-${model.modality}.golden.json")
                    if(bin.exists() && golden.exists()) runCatching { model.attachLite(bin.readBytes(),golden.readText()) }
                    models.put(model.modality,model)?.close()
                } else model.close()
            } }
        }
        val root=LinearLayout(this).apply {
            orientation=LinearLayout.VERTICAL; setBackgroundColor(navy); setPadding(dp(12),dp(10),dp(12),dp(10))
            androidx.core.view.ViewCompat.setOnApplyWindowInsetsListener(this) { v,insets ->
                val b=insets.getInsets(androidx.core.view.WindowInsetsCompat.Type.systemBars())
                v.setPadding(dp(12)+b.left,dp(10)+b.top,dp(12)+b.right,dp(10)+b.bottom); insets
            }
        }
        root.addView(text("ทดลองวนอัตโนมัติ",22,mint))
        root.addView(text("ตั้งกล้องให้นิ่ง เห็นพื้นที่ฝาและลูกเต๋าทั้ง 3 ลูก",14,muted))
        status=text("ค้นหากรอบอัตโนมัติ · วางลูกเต๋า 3 ลูกให้เห็นหน้าชัด",14,pale)
        root.addView(status)
        preview=PreviewView(this).apply {
            scaleType=PreviewView.ScaleType.FIT_CENTER
            implementationMode=PreviewView.ImplementationMode.COMPATIBLE
        }
        overlay=RoiOverlay()
        val frame=FrameLayout(this)
        frame.addView(preview,FrameLayout.LayoutParams(-1,-1))
        frame.addView(overlay,FrameLayout.LayoutParams(-1,-1))
        root.addView(frame,LinearLayout.LayoutParams(-1,0,1f))
        captureButton=button("เก็บตัวอย่างฝาปิด") {
            if(running || busy || pending!=null) return@button
            if(cycle.captureClosed()) {
                startButton.isEnabled=true; message("เก็บฝาปิดแล้ว เปิดฝาให้เห็นแต้มทั้ง 3 ก่อนเริ่ม")
            } else message("ยังเก็บไม่ได้ · ให้ฝาปิดนิ่ง ไม่มีมือบัง และมีขอบชัดในกรอบ")
        }
        captureButton.isEnabled=false
        startButton=button("เริ่มวนอัตโนมัติ") { startCycle() }
        startButton.isEnabled=false
        root.addView(row(captureButton,startButton))
        root.addView(row(button("หยุด") { stopCycle() },button("กรอกผลเอง") { manualTruth() },
            button("ข้ามผลจริง") { skipPending() }))
        cycle.evidenceEnabled=prefs.getBoolean("cycle_evidence",false)
        root.addView(CheckBox(this).apply {
            text="เก็บภาพขาวดำในกรอบหลังเปิดฝาเพื่อทวนผล"
            setTextColor(pale); isChecked=cycle.evidenceEnabled
            setOnCheckedChangeListener { _,checked ->
                if(running || busy || pending!=null) {
                    if(checked!=cycle.evidenceEnabled) isChecked=cycle.evidenceEnabled
                    message("หยุดรอบอัตโนมัติก่อนเปลี่ยนการเก็บภาพ")
                } else {
                    cycle.evidenceEnabled=checked; prefs.edit().putBoolean("cycle_evidence",checked).apply()
                }
            }
        })
        result=text("ยังไม่มีผลประเมิน",17,mint)
        root.addView(result)
        autoButton=button("หากรอบใหม่") {
            if(!running && !busy && pending==null) {
                autoRoi.reset(); startButton.isEnabled=false; captureButton.isEnabled=false
                message("ค้นหากรอบอัตโนมัติ · วางลูกเต๋า 3 ลูกให้เห็นหน้าชัด")
            }
        }
        root.addView(row(autoButton,button("ตั้งผลตอบแทน") { payoutSettings() },button("ปิดกล้อง") { stopCycle(); finish() }))
        setContentView(root)
    }

    override fun onStart() {
        super.onStart(); visible=true
        val missing=arrayOf(Manifest.permission.CAMERA,Manifest.permission.RECORD_AUDIO).filterNot(::granted)
        if(missing.isNotEmpty() && !permissionRequested) {
            permissionRequested=true; permissions.launch(missing.toTypedArray())
        } else if(granted(Manifest.permission.CAMERA)) bind()
        else message("ต้องอนุญาตกล้องเพื่อเริ่ม")
    }
    private fun bind() {
        if(!visible) return
        if(!OpticalFlow.available) { message("เปิด OpenCV ไม่ได้ · โหมดวนอัตโนมัติต้องใช้ OpenCV"); return }
        val future=ProcessCameraProvider.getInstance(this)
        future.addListener({
            if(!visible) return@addListener
            try {
                val p=future.get(); provider=p
                val view=Preview.Builder().setTargetAspectRatio(AspectRatio.RATIO_4_3).build()
                view.setSurfaceProvider(preview.surfaceProvider)
                val a=ImageAnalysis.Builder().setTargetAspectRatio(AspectRatio.RATIO_4_3)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
                source?.stop()
                source=CameraXFrameSource(a,executor).also { src ->
                    src.start({ frame ->
                        val setup=autoRoi.observe(frame)
                        val f=if(running) vision.analyze(frame) else null
                        val observation=if(!autoRoi.active) cycle.analyze(frame) else null
                        val evidence=if(observation!=null) cycle.latest?.evidence else null
                        val frameAspect=if(frame.rotation==90 || frame.rotation==270)
                            frame.height.toFloat()/frame.width else frame.width.toFloat()/frame.height
                        runOnUiThread {
                            if(visible) {
                                aspect=frameAspect; overlay.invalidate()
                                if(!running && !busy) when(setup) {
                                    AutoRoiEvent.PlaceLid -> message("พบลูกเต๋า 3 ลูก · วางฝาครอบแล้วเอามือออก")
                                    AutoRoiEvent.Proposed -> message("พบพื้นที่ฝา · กำลังเก็บภาพฝาปิด")
                                    AutoRoiEvent.ReferenceChanged -> message("ภาพฝาเปลี่ยน · วางฝาที่เดิมให้นิ่ง หรือกดหากรอบใหม่")
                                    AutoRoiEvent.Ready -> {
                                        startButton.isEnabled=true; captureButton.isEnabled=false
                                        message("ตั้งกรอบแล้ว · เปิดฝาให้เห็นเต๋าทั้ง 3 แล้วกดเริ่ม")
                                    }
                                    AutoRoiEvent.None -> Unit
                                }
                                if(running && !busy && f!=null) process(f,observation,evidence)
                            }
                        }
                    }, { e -> runOnUiThread { if(visible) message("อ่านภาพไม่ได้ · ${e.message}") } })
                }
                p.unbindAll()
                p.bindToLifecycle(this,androidx.camera.core.CameraSelector.DEFAULT_BACK_CAMERA,view,a)
                if(prefs.getBoolean("phone_motion",true)) phone.start()
            } catch(e: Exception) { message("เปิดกล้องไม่ได้ · ${e.message}") }
        },ContextCompat.getMainExecutor(this))
    }

    private fun available(): Set<String> {
        val first=models.values.firstOrNull { it.policyId==policy && it.qualified } ?: return emptySet()
        val required=first.requiredModalities
        if(required.isEmpty() || required.any { models[it]?.let { m ->
                !m.qualified || m.policyId!=policy || m.requiredModalities!=required
            } != false }) return emptySet()
        return required
    }
    private fun startCycle() {
        if(running || busy || pending!=null) return
        if(!OpticalFlow.available || !cycle.calibrated) { message("ต้องเก็บตัวอย่างฝาปิดก่อน"); return }
        if(!granted(Manifest.permission.RECORD_AUDIO)) {
            message("ไม่ได้รับสิทธิ์ไมค์ · ใช้ภาพอย่างเดียว")
        }
        busy=true; startButton.isEnabled=false
        initJob=lifecycleScope.launch {
            try {
                audioEnabled=false
                if(granted(Manifest.permission.RECORD_AUDIO) && audio.calibrate()) {
                    repeat(8) { i -> message("สอบเทียบเสียงพื้นหลัง · อย่าเขย่า · ${i+1}/8 วิ"); delay(1000) }
                    audioEnabled=audio.noiseProfile.snapshot(System.nanoTime()).calibrated
                }
                if(!visible) return@launch
                var id=prefs.getString("cycle_session",null) ?: "cycle-${UUID.randomUUID()}"
                var rows=withContext(Dispatchers.IO) { db.rounds().inSession(id) }
                if(rows.size>=10) { id="cycle-${UUID.randomUUID()}"; rows=emptyList() }
                session=id; round=(rows.maxOfOrNull { it.indexInSession } ?: 0)+1
                selected=rows.any { it.selectedNumber!=null }
                prefs.edit().putString("cycle_session",id).apply()
                vision.select((cycle.roi.left+cycle.roi.right)/2,(cycle.roi.top+cycle.roi.bottom)/2)
                vision.reset()
                if(audioEnabled) audioEnabled=audio.start() else audio.stop()
                protocol.start(); running=true
                captureButton.isEnabled=false; autoButton.isEnabled=false; overlay.isEnabled=false
                result.text="รอเห็นแต้ม 3 ลูกก่อนปิดฝา"
                message("รอบ $round/10 · รอเห็นลูกเต๋าทั้ง 3 ลูก · ไมค์ ${if(audioEnabled) "เปิด" else "ปิด"}")
            } catch(e: Exception) { message("เริ่มไม่ได้ · ${e.message}") }
            finally { busy=false; if(!running) startButton.isEnabled=cycle.calibrated }
        }
    }
    private fun process(f: MotionFrame, obs: CycleObservation?, evidence: CycleEvidence?) {
        val event=if(obs!=null) protocol.observe(obs) else CycleEvent.None
        if(shaking && event !is CycleEvent.Missed) features.add(f)
        when(event) {
            CycleEvent.ShakeStarted -> {
                shaking=true; started=System.nanoTime(); features=RoundFeatures(); features.add(f); phone.begin()
                result.text="กำลังเก็บภาพและเสียง · รอหยุดเขย่า"
                if(audioEnabled) audio.begin(null)
                message("รอบ $round/10 · กำลังเขย่า")
            }
            CycleEvent.Lock -> finishRound(null)
            is CycleEvent.Missed -> finishRound(event.reason)
            is CycleEvent.Reveal -> saveTruth(event.reading.signature,"auto_pips",event.reading.confidence,evidence)
            CycleEvent.None -> if(obs!=null && !shaking) {
                val phase=when(protocol.phase) {
                    CyclePhase.WAIT_OPEN -> "รอเห็นแต้มทั้ง 3 ลูก"
                    CyclePhase.OPEN_READY -> "เห็นลูกเต๋าแล้ว · รอปิดฝา"
                    CyclePhase.COVERED -> "ฝาปิดแล้ว · รอเขย่า"
                    CyclePhase.WAIT_REVEAL -> "ล็อกผลแล้ว · เปิดฝาเพื่อบันทึก"
                    else -> null
                }
                if(phase!=null) message("รอบ $round/10 · $phase")
            }
        }
    }
    private fun finishRound(invalid: String?) {
        if(!shaking || busy) return
        shaking=false; busy=true
        val stop=System.nanoTime()
        val a=if(audioEnabled) audio.end() else AudioSummary()
        val motion=phone.end()
        val vector=features.vector((stop-started)/1e9,a)
        val visual=invalid==null && !motion.excessive && vector[0]>.4 && features.visualReason()=="OK"
        val sound=invalid==null && a.quality.grade==SignalGrade.GOOD
        val sync=EventAlignment.estimate(features.samples(),a.levels)
        val mode=if(invalid==null) QualityRules.route(visual,sound,sync.usable,available()) else null
        val model=mode?.let { models[it] }
        val estimates=if(model!=null && model.inDomain(vector)) runCatching { model.infer(vector) }.getOrNull() else null
        val best=estimates?.maxByOrNull { it.hitProbability }
        val choice=Selection.choose(estimates.orEmpty(),model?.threshold ?: 1.0,selected,model!=null)
        val reason=invalid ?: when {
            choice!=null -> "SELECTED"
            model==null -> "MODEL_UNAVAILABLE_OR_QUALITY"
            estimates==null -> "OUT_OF_DISTRIBUTION"
            selected -> "SESSION_ALREADY_SELECTED"
            else -> "BELOW_THRESHOLD"
        }
        val payoffs=readPayoffs()
        val ev=best?.let { b -> payoffs?.let { v -> DiceMath.ev(b.countProbabilities,v.copyOfRange(0,4),v[4]) } }
        val env=JSONObject().apply {
            put("cycle_mode",true); put("cycle_invalid",invalid!=null)
            val r=cycle.roi
            put("roi_mode",if(autoRoi.calibratedAutomatically) "automatic" else "manual")
            put("roi_normalized",JSONArray(listOf(r.left,r.top,r.right,r.bottom)))
            put("cycle_closed_similarity",cycle.latest?.observation?.closedSimilarity ?: 0.0)
            put("visual_good",visual); put("audio_good",sound); put("sync_ok",invalid==null && sync.usable)
            put("noise_category",prefs.getString("noise_category","unlabelled") ?: "unlabelled")
            put("environment_id",prefs.getString("environment_id","unlabelled") ?: "unlabelled")
            put("tracking_backend",vision.backend); put("audio_video_offset_ms",sync.lagMs ?: JSONObject.NULL)
            put("sync_correlation",sync.correlation ?: JSONObject.NULL)
            put("phone_accel_samples",motion.accelerationSamples); put("phone_gyro_samples",motion.gyroSamples)
            put("phone_accel_rms_m_s2",motion.accelerationRms); put("phone_gyro_rms_rad_s",motion.gyroRms)
            put("modality",mode ?: JSONObject.NULL); put("skip_reason",reason)
            if(payoffs!=null) put("cycle_net_payoffs_and_fee",JSONArray(payoffs.toList()))
        }
        val rec=RoundRecord(UUID.randomUUID().toString(),session,round,started,stop,System.nanoTime(),
            featuresJson=JSONArray(vector.toList()).toString(),featureVersion=Features.CYCLE_VERSION,
            selectedNumber=choice?.number,hypothesisNumber=best?.number ?: 4,probability=best?.hitProbability,
            countProbJson=best?.let { JSONArray(it.countProbabilities.toList()).toString() },
            modelVersion=model?.version ?: "none",qualityOk=visual && sound && sync.usable,
            status=reason,environmentJson=env.toString())
        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) { db.rounds().insert(rec) }
                pending=rec
                startButton.isEnabled=false
                if(choice!=null) selected=true
                if(running) {
                    protocol.locked()
                    window.decorView.performHapticFeedback(HapticFeedbackConstants.CONFIRM)
                }
                val why=when(reason) {
                    "SELECTED" -> "ผ่านเกณฑ์ทดลอง"
                    "MODEL_UNAVAILABLE_OR_QUALITY" -> "ไม่มีโมเดลที่ผ่านเกณฑ์หรือสัญญาณไม่พอ"
                    "OUT_OF_DISTRIBUTION" -> "ข้อมูลอยู่นอกขอบเขตโมเดล"
                    "SESSION_ALREADY_SELECTED" -> "เลือกครบ 1 รอบในชุดนี้แล้ว"
                    "BELOW_THRESHOLD" -> "ต่ำกว่าเกณฑ์ทดลอง"
                    else -> "ตรวจรอบไม่ได้"
                }
                result.text=if(best!=null) {
                    "เลข ${best.number} · ${DiceMath.percent(best.hitProbability)} (ทดลอง)\n"+
                        "${if(choice==null) "งดเลือก" else "เลือกเพื่อทดลอง"} · $why\n"+
                        (if(ev!=null) "EV สุทธิ ${"%.3f".format(java.util.Locale.US,ev)} ต่อทุน 1 · ${if(choice!=null && ev>0) "บวกตามโมเดล" else "ควรงด"}"
                        else "ยังไม่มีผลตอบแทนสำหรับคำนวณความคุ้มค่า")
                } else "งดเลือก · $why\nพื้นฐานเลขเดียว 42.13% เมื่อเต๋ายุติธรรมและอิสระ"
                message(if(running) "รอบ $round/10 · ล็อกแล้ว · เปิดฝาเพื่อบันทึกแต้มอัตโนมัติ"
                    else "หยุดแล้ว · กรอกผลเองหรือข้ามผลจริง")
            } catch(e: Exception) {
                running=false; protocol.reset(); message("บันทึกรอบไม่ได้ · หยุดโหมดอัตโนมัติ")
            } finally { busy=false }
        }
    }
    private fun saveTruth(dice: List<Int>, sourceName: String, confidence: Double?=null, evidence: CycleEvidence?=null) {
        val rec=pending ?: return
        if(busy || dice.size!=3 || dice.any { it !in 1..6 }) return
        busy=true
        val env=JSONObject(rec.environmentJson).apply {
            put("label_source",sourceName)
            if(confidence!=null) put("pip_confidence",confidence)
        }
        val updated=rec.copy(truthJson=JSONArray(dice).toString(),revealedNs=System.nanoTime(),
            status=rec.status+"_COMPLETE",environmentJson=env.toString())
        lifecycleScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    val photo=if(evidence!=null) saveEvidence(rec.id,evidence) else false
                    if(evidence!=null) env.put("evidence_saved",photo)
                    db.rounds().update(updated.copy(mediaPrefix=if(photo) rec.id else null,environmentJson=env.toString()))
                }
                pending=null; result.text="บันทึกแต้มจริง ${dice.joinToString(" · ")} · ${if(sourceName=="auto_pips") "อัตโนมัติ" else "กรอกเอง"}"
                advance()
            } catch(e: Exception) { protocol.reset(); running=false; message("บันทึกผลจริงไม่ได้ · กรุณาลองอีกครั้ง") }
            finally { busy=false }
        }
    }
    private fun saveEvidence(id: String, frame: CycleEvidence): Boolean {
        val dir=File(filesDir,"media").apply { mkdirs() }
        val target=File(dir,"$id.truth.jpg")
        return try {
            val pixels=IntArray(frame.gray.size) { i ->
                val v=frame.gray[i].toInt() and 255; Color.rgb(v,v,v)
            }
            val bitmap=Bitmap.createBitmap(pixels,frame.width,frame.height,Bitmap.Config.ARGB_8888)
            try { target.outputStream().use { bitmap.compress(Bitmap.CompressFormat.JPEG,90,it) } }
            finally { bitmap.recycle() }
        } catch(e: Exception) { target.delete(); false }
    }
    private fun advance() {
        if(!running) { protocol.reset(); startButton.isEnabled=cycle.calibrated; return }
        if(round>=10) {
            session="cycle-${UUID.randomUUID()}"; round=1; selected=false
            prefs.edit().putString("cycle_session",session).apply()
        } else round++
        protocol.saved()
        message("รอบ $round/10 · บันทึกแล้ว · รอเห็นลูกเต๋าทั้ง 3 ลูก")
    }
    private fun manualTruth() {
        if(pending==null || busy) { message("รอให้ล็อกรอบก่อน"); return }
        val box=LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setPadding(dp(16),0,dp(16),0) }
        val inputs=(1..3).map { i ->
            box.addView(text("ลูกที่ $i",14,pale))
            Spinner(this).also { it.adapter=ArrayAdapter(this,android.R.layout.simple_spinner_dropdown_item,(1..6).map(Int::toString)); box.addView(it) }
        }
        android.app.AlertDialog.Builder(this).setTitle("ยืนยันผลหลังเปิดฝา").setView(box)
            .setNegativeButton("ยกเลิก",null).setPositiveButton("บันทึก") { _,_ ->
                saveTruth(inputs.map { it.selectedItemPosition+1 },"manual")
            }.show()
    }
    private fun readPayoffs(): DoubleArray? = runCatching {
        val a=JSONArray(prefs.getString("cycle_payoffs",""))
        DoubleArray(5) { a.getDouble(it) }.takeIf { it.all(Double::isFinite) && it[4]>=0 }
    }.getOrNull()
    private fun payoutSettings() {
        if(running || busy || pending!=null) { message("หยุดรอบอัตโนมัติก่อนตั้งผลตอบแทน"); return }
        val current=readPayoffs()
        val box=LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setPadding(dp(16),0,dp(16),0) }
        val inputs=listOf("สุทธิเมื่อถูก 0 ลูก","สุทธิเมื่อถูก 1 ลูก","สุทธิเมื่อถูก 2 ลูก","สุทธิเมื่อถูก 3 ลูก","ค่าธรรมเนียมต่อทุน 1")
            .mapIndexed { i,s ->
                box.addView(text(s,14,pale))
                EditText(this).apply {
                    setTextColor(pale); inputType=android.text.InputType.TYPE_CLASS_NUMBER or
                        android.text.InputType.TYPE_NUMBER_FLAG_DECIMAL or android.text.InputType.TYPE_NUMBER_FLAG_SIGNED
                    setText(current?.get(i)?.toString() ?: if(i==4) "0" else ""); box.addView(this)
                }
            }
        val dialog=android.app.AlertDialog.Builder(this).setTitle("ผลสุทธิต่อทุน 1")
            .setMessage("กรอกตามกติกาจริง ค่าขาดทุนใช้เลขติดลบ")
            .setView(ScrollView(this).apply { addView(box) }).setNegativeButton("ยกเลิก",null)
            .setNeutralButton("ล้างค่า") { _,_ -> prefs.edit().remove("cycle_payoffs").apply() }
            .setPositiveButton("บันทึก",null).create()
        dialog.setOnShowListener {
            dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val v=inputs.map { it.text.toString().toDoubleOrNull() }
                if(v.any { it==null || !it.isFinite() } || v[4]!!<0) {
                    Toast.makeText(this,"กรอกตัวเลขให้ครบและค่าธรรมเนียมต้องไม่ติดลบ",Toast.LENGTH_SHORT).show()
                } else {
                    prefs.edit().putString("cycle_payoffs",JSONArray(v.map { it!! }).toString()).apply(); dialog.dismiss()
                }
            }
        }
        dialog.show()
    }
    private fun skipPending() {
        val rec=pending ?: return
        if(busy) return
        android.app.AlertDialog.Builder(this).setTitle("ข้ามผลจริงของรอบนี้?")
            .setMessage("ระบบจะเก็บรอบที่ไม่มีผลจริงไว้และไม่ใช้ฝึกโมเดล")
            .setNegativeButton("ยกเลิก",null).setPositiveButton("ข้าม") { _,_ ->
                busy=true
                lifecycleScope.launch {
                    try {
                        withContext(Dispatchers.IO) { db.rounds().update(rec.copy(status=rec.status+"_INCOMPLETE")) }
                        pending=null; advance()
                    } catch(e: Exception) { message("ข้ามผลไม่ได้") } finally { busy=false }
                }
            }.show()
    }
    private fun stopCycle() {
        initJob?.cancel(); initJob=null
        running=false; protocol.reset()
        if(shaking) { audio.end(); phone.end(); shaking=false }
        audio.stop()
        captureButton.isEnabled=!autoRoi.active; autoButton.isEnabled=true
        startButton.isEnabled=cycle.calibrated && pending==null
        overlay.isEnabled=true
        message(if(pending!=null) "หยุดแล้ว · กรอกผลเองหรือข้ามผลจริง" else "หยุดอัตโนมัติแล้ว · กล้องยังเปิดอยู่")
    }
    override fun onStop() {
        visible=false
        stopCycle()
        source?.stop(); source=null; provider?.unbindAll(); phone.stop()
        autoRoi.reset(); startButton.isEnabled=false; captureButton.isEnabled=false
        super.onStop()
    }
    override fun onDestroy() {
        source?.stop(); audio.stop(); phone.stop(); executor.shutdown()
        models.values.forEach { it.close() }; db.close(); super.onDestroy()
    }

    private inner class RoiOverlay: View(this@CycleActivity) {
        private val paint=Paint(Paint.ANTI_ALIAS_FLAG)
        private var downX=0f; private var downY=0f
        private var draft: CycleRoi?=null
        private fun bounds(): RectF {
            val w=min(width.toFloat(),height*aspect); val h=w/aspect
            return RectF((width-w)/2,(height-h)/2,(width+w)/2,(height+h)/2)
        }
        override fun onDraw(canvas: Canvas) {
            val b=bounds(); val r=draft ?: autoRoi.guide ?: if(autoRoi.active) return else cycle.roi
            paint.color=mint; paint.style=Paint.Style.STROKE; paint.strokeWidth=dp(2).toFloat()
            canvas.drawRect(b.left+r.left*b.width(),b.top+r.top*b.height(),
                b.left+r.right*b.width(),b.top+r.bottom*b.height(),paint)
        }
        override fun onTouchEvent(e: MotionEvent): Boolean {
            if(!isEnabled || running || busy) return false
            val b=bounds()
            val x=((e.x-b.left)/b.width()).coerceIn(0f,1f)
            val y=((e.y-b.top)/b.height()).coerceIn(0f,1f)
            when(e.actionMasked) {
                MotionEvent.ACTION_DOWN -> { downX=x; downY=y; return true }
                MotionEvent.ACTION_MOVE,MotionEvent.ACTION_UP -> {
                    val r=CycleRoi(min(downX,x),min(downY,y),max(downX,x),max(downY,y))
                    draft=r; invalidate()
                    if(e.actionMasked==MotionEvent.ACTION_UP) {
                        if(r.width>=.15f && r.height>=.15f) {
                            autoRoi.disable()
                            cycle.setRoi(r); startButton.isEnabled=false
                            captureButton.isEnabled=true
                            message("ปรับกรอบแล้ว · วางฝาปิดนิ่งและเก็บตัวอย่าง")
                        }
                        draft=null; invalidate()
                    }
                    return true
                }
            }
            return true
        }
    }
}
