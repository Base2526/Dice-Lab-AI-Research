package th.dicelab.research

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.*

data class AudioSummary(val rms: Double=0.0,val peak: Double=0.0,val centroid: Double=0.0,
    val flux: Double=0.0,val onsets: Double=0.0,val interval: Double=0.0,val snr: Double=0.0,
    val mfcc: DoubleArray=DoubleArray(13), val frames: Int=0,
    val quality: AudioQuality=AudioQuality(SignalGrade.UNAVAILABLE,null,0.0,0.0,false,0.0,"AUDIO_UNAVAILABLE"),
    val levels: List<TimedLevel> = emptyList(), val filteredOnsets: Int=0,
    val rawImpactTimes: List<Double> = emptyList(), val filteredImpactTimes: List<Double> = emptyList())

data class LiveImpact(val ns: Long,val filtered: Boolean)

/** Timestamp estimates use the read completion clock. Hardware delay must be calibrated separately. */
class AudioEngine {
    private val running=AtomicBoolean(false)
    private var recorder: AudioRecord?=null
    private var thread: Thread?=null
    private val lock=Any()
    val noiseProfile=NoiseProfile()
    private var filteredOnsets=0
    private var filteredLast=0L
    private var filteredIntervalSum=0.0
    private var filteredIntervals=0
    private var clipped=0L
    private var sampleCount=0L
    private val levels=ArrayList<TimedLevel>()
    private val rawImpactTimes=ArrayList<Double>()
    private val filteredImpactTimes=ArrayList<Double>()
    @Volatile var waveform=FloatArray(0)
        private set
    @Volatile var liveImpacts: List<LiveImpact> = emptyList()
        private set
    @Volatile var rawSpectrum=FloatArray(0)
        private set
    private var collecting=false
    private var output: FileOutputStream?=null
    private var frames=0
    private var rmsSum=0.0; private var peakMax=0.0; private var centroidSum=0.0
    private var fluxSum=0.0; private var onsetCount=0; private var intervalSum=0.0
    private var intervals=0; private var lastOnset=0L; private var startNs=0L
    private var noise=0.003
    private val mfccSum=DoubleArray(13)
    @Volatile var spectrum=FloatArray(0)
        private set
    @Volatile var level=0.0
        private set
    @Volatile var sampleRate=0
        private set
    @Volatile var error: String?=null
        private set

    @SuppressLint("MissingPermission")
    fun start(): Boolean {
        if(running.get()) return true
        if(recorder!=null) stop()
        return try {
            val rate=listOf(48000,44100).firstOrNull {
                AudioRecord.getMinBufferSize(it,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT)>0
            } ?: error("ไม่พบอัตราตัวอย่างเสียงที่รองรับ")
            val min=AudioRecord.getMinBufferSize(rate,AudioFormat.CHANNEL_IN_MONO,AudioFormat.ENCODING_PCM_16BIT)
            val r=AudioRecord(MediaRecorder.AudioSource.MIC,rate,AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,max(min,4096)*2)
            check(r.state==AudioRecord.STATE_INITIALIZED)
            r.startRecording()
            recorder=r; sampleRate=r.sampleRate; running.set(true); error=null
            thread=Thread({
                try { capture(r) }
                catch(e: Exception) { error=e.message ?: "อ่านเสียงไม่สำเร็จ" }
                finally {
                    running.set(false); sampleRate=0
                    if(error!=null) noiseProfile.reset()
                }
            },"dice-audio").also { it.start() }
            true
        } catch(e: Exception) { error=e.message ?: "เปิดไมโครโฟนไม่ได้"; false }
    }
    private fun capture(r: AudioRecord) {
        val n=1024; val samples=ShortArray(n); val fft=AudioSpectrum(n,r.sampleRate)
        var previous=DoubleArray(n/2)
        var fluxAverage=0.0
        var priorFiltered=FloatArray(0)
        var filteredFluxAverage=0.0
        val impactHistory=ArrayList<LiveImpact>()
        var lastLiveRaw=0L; var lastLiveFiltered=0L
        fun recordImpact(now: Long,filtered: Boolean) {
            impactHistory.add(LiveImpact(now,filtered))
            while(impactHistory.size>128 || (impactHistory.isNotEmpty() && now-impactHistory.first().ns>4_000_000_000L))
                impactHistory.removeAt(0)
            liveImpacts=impactHistory.toList()
        }
        while(running.get()) {
            val read=r.read(samples,0,n,AudioRecord.READ_BLOCKING)
            if(read<=0) { if(read<0) { error="อ่านเสียงไม่สำเร็จ ($read)"; break }; continue }
            if(read<n) continue
            val now=System.nanoTime()
            var energy=0.0; var peak=0.0; var clips=0
            for(s in samples) { val v=s/32768.0; energy+=v*v; peak=max(peak,abs(v)); if(abs(v)>=.999) clips++ }
            val rms=sqrt(energy/n); level=rms
            waveform=FloatArray(256) { samples[it*4]/32768f }
            val spectrum=fft.analyze(samples)
            rawSpectrum=FloatArray(48) { spectrum.mag[it].toFloat() }
            val filtered=noiseProfile.observe(now,rms,spectrum.mag,synchronized(lock) { !collecting })
            this.spectrum=filtered.copyOf(48)
            var filteredFlux=0.0
            if(priorFiltered.size==filtered.size) for(i in filtered.indices)
                filteredFlux+=max(0f,filtered[i]-priorFiltered[i])
            filteredFlux/=filtered.size
            val filteredOnset=filteredFlux>max(.000002,filteredFluxAverage*2.2)
            filteredFluxAverage=.9*filteredFluxAverage+.1*filteredFlux
            priorFiltered=filtered
            var flux=0.0
            for(i in spectrum.mag.indices) {
                val m=spectrum.mag[i]; flux+=max(0.0,m-previous[i])
            }
            flux/=spectrum.mag.size
            
            val onset=flux>max(0.00008,fluxAverage*2.2) && rms>noise*1.7
            fluxAverage=.9*fluxAverage+.1*flux
            if(onset && (lastLiveRaw==0L || now-lastLiveRaw>70_000_000L)) {
                recordImpact(now,false); lastLiveRaw=now
            }
            if(filteredOnset && (lastLiveFiltered==0L || now-lastLiveFiltered>70_000_000L)) {
                recordImpact(now,true); lastLiveFiltered=now
            }
            previous=spectrum.mag
            synchronized(lock) {
                if(!collecting) noise=(.99*noise+.01*rms).coerceIn(.00001,1.0)
                if(collecting) {
                    var filteredTotal=0.0; var filteredWeighted=0.0
                    for(i in filtered.indices) { val m=filtered[i].toDouble(); filteredTotal+=m; filteredWeighted+=m*i*r.sampleRate/n }
                    frames++; rmsSum+=rms; peakMax=max(peakMax,peak)
                    centroidSum+=if(filteredTotal>1e-9) filteredWeighted/filteredTotal else 0.0
                    fluxSum+=filteredFlux
                    clipped+=clips; sampleCount+=n
                    if(levels.size<1500) levels.add(TimedLevel(now,rms))
                    val filteredMfcc=fft.mfcc(filtered)
                    for(i in mfccSum.indices) mfccSum[i]+=filteredMfcc[i]
                    if(filteredOnset && (filteredLast==0L || now-filteredLast>70000000L)) {
                        if(filteredLast!=0L) { filteredIntervalSum+=(now-filteredLast)/1e9; filteredIntervals++ }
                        filteredOnsets++; filteredLast=now
                        if(filteredImpactTimes.size<500) filteredImpactTimes.add((now-startNs)/1e9)
                    }
                    if(onset && (lastOnset==0L || now-lastOnset>70000000L)) {
                        if(lastOnset!=0L) { intervalSum+=(now-lastOnset)/1e9; intervals++ }
                        lastOnset=now; onsetCount++
                        if(rawImpactTimes.size<500) rawImpactTimes.add((now-startNs)/1e9)
                    }
                    output?.let { out ->
                        try {
                            val bytes=ByteArray(read*2)
                            for(i in 0 until read) { bytes[2*i]=(samples[i].toInt() and 255).toByte(); bytes[2*i+1]=(samples[i].toInt() shr 8).toByte() }
                            out.write(bytes)
                        } catch(e: Exception) { error="บันทึกเสียงไม่ได้"; runCatching { out.close() }; output=null }
                    }
                }
            }
        }
        running.set(false)
    }
    fun calibrate(): Boolean {
        if(!start()) return false
        synchronized(lock) { if(collecting) return false }
        noiseProfile.begin(System.nanoTime())
        return true
    }
    fun begin(rawFile: File?) = synchronized(lock) {
        frames=0; rmsSum=0.0; peakMax=0.0; centroidSum=0.0; fluxSum=0.0
        onsetCount=0; intervalSum=0.0; intervals=0; lastOnset=0L; startNs=System.nanoTime()
        mfccSum.fill(0.0); clipped=0; sampleCount=0; levels.clear(); rawImpactTimes.clear(); filteredImpactTimes.clear(); filteredOnsets=0; filteredLast=0; filteredIntervalSum=0.0; filteredIntervals=0
        output=rawFile?.let { runCatching { FileOutputStream(it) }.getOrElse { error="สร้างไฟล์เสียงไม่ได้"; null } }
        collecting=true
    }
    fun end(): AudioSummary = synchronized(lock) {
        collecting=false; runCatching { output?.close() }; output=null
        val d=frames.coerceAtLeast(1).toDouble()
        val rms=rmsSum/d
        val profile=noiseProfile.snapshot(System.nanoTime())
        val clip=clipped.toDouble()/sampleCount.coerceAtLeast(1)
        val snr=noiseProfile.estimatedSnr(rms)
        val quality=QualityRules.audio(profile.calibrated,snr,clip,frames,profile.driftDb,filteredOnsets.toDouble(),profile.spreadDb)
        AudioSummary(rms,peakMax,centroidSum/d,fluxSum/d,onsetCount.toDouble(),
            if(filteredIntervals>0) filteredIntervalSum/filteredIntervals else 0.0,
            snr ?: 20*log10((rms+1e-9)/(noise+1e-9)),
            DoubleArray(13) { mfccSum[it]/d },frames,quality,levels.toList(),filteredOnsets,rawImpactTimes.toList(),filteredImpactTimes.toList())
    }
    fun stop(keepCalibration: Boolean=false) {
        running.set(false)
        runCatching { recorder?.stop() }
        thread?.join(1000)
        synchronized(lock) { collecting=false; runCatching { output?.close() }; output=null }
        runCatching { recorder?.release() }; recorder=null; thread=null
        sampleRate=0; level=0.0; spectrum=FloatArray(0); rawSpectrum=FloatArray(0)
        waveform=FloatArray(0); liveImpacts=emptyList()
        if(!keepCalibration) noiseProfile.reset()
    }
}

private data class Spectrum(val mag: DoubleArray)
private class AudioSpectrum(private val n: Int,private val rate: Int) {
    private val window=DoubleArray(n) { .5-.5*cos(2*PI*it/(n-1)) }
    private val melBins=IntArray(28) { i ->
        val melMax=2595*log10(1+rate/2.0/700)
        val hz=700*(10.0.pow((melMax*i/27)/2595)-1)
        ((n+1)*hz/rate).toInt().coerceIn(0,n/2)
    }
    fun analyze(samples: ShortArray): Spectrum {
        val re=DoubleArray(n) { samples[it]/32768.0*window[it] }; val im=DoubleArray(n)
        var j=0
        for(i in 1 until n) {
            var bit=n shr 1
            while(j and bit != 0) { j=j xor bit; bit=bit shr 1 }
            j=j xor bit
            if(i<j) { val t=re[i]; re[i]=re[j]; re[j]=t }
        }
        var len=2
        while(len<=n) {
            val a=-2*PI/len
            for(i in 0 until n step len) for(k in 0 until len/2) {
                val c=cos(a*k); val s=sin(a*k); val u=i+k; val v=u+len/2
                val tr=re[v]*c-im[v]*s; val ti=re[v]*s+im[v]*c
                re[v]=re[u]-tr; im[v]=im[u]-ti; re[u]+=tr; im[u]+=ti
            }
            len*=2
        }
        val mag=DoubleArray(n/2) { sqrt(re[it]*re[it]+im[it]*im[it])/n }
        return Spectrum(mag)
    }
    fun mfcc(mag: FloatArray): DoubleArray {
        val mel=DoubleArray(26) { m ->
            val l=melBins[m]; val c=melBins[m+1]; val r=melBins[m+2]; var e=0.0
            for(k in l until c) e+=mag[k]*mag[k]*(k-l).toDouble()/(c-l).coerceAtLeast(1)
            for(k in c until r.coerceAtMost(n/2)) e+=mag[k]*mag[k]*(r-k).toDouble()/(r-c).coerceAtLeast(1)
            ln(e.coerceAtLeast(1e-12))
        }
        return DoubleArray(13) { k -> mel.indices.sumOf { m -> mel[m]*cos(PI*k*(m+.5)/26) } }
    }
}
