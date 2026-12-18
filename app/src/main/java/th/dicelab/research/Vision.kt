package th.dicelab.research

import androidx.camera.core.ImageProxy
import kotlin.math.*

data class MotionFrame(val ns: Long,val speed: Double,val quality: Double,val brightness: Double,
    val sharpness: Double,val cx: Float,val cy: Float,val aspect: Float,val cameraNs: Long,
    val cameraShift: Double=0.0,val processingMs: Double=0.0,val width: Int=0,val height: Int=0)

class VisionTracker {
    private val w=96
    private val h=128
    private var prev: IntArray?=null
    @Volatile private var resetRequested=false
    @Volatile var centerX=.5f
        private set
    @Volatile var centerY=.5f
        private set
    fun select(x: Float,y: Float) {
        centerX=x.coerceIn(.16f,.84f); centerY=y.coerceIn(.16f,.84f); resetRequested=true
    }
    fun reset() { resetRequested=true }
    fun analyze(image: ImageProxy): MotionFrame {
        val received=System.nanoTime()
        val plane=image.planes[0]
        val buf=plane.buffer
        val base=buf.position()
        val iw=image.width; val ih=image.height; val rotation=image.imageInfo.rotationDegrees
        val aspect=if(rotation==90||rotation==270) ih.toFloat()/iw else iw.toFloat()/ih
        val a=IntArray(w*h)
        for(y in 0 until h) for(x in 0 until w) {
            val u=(x+.5f)/w; val v=(y+.5f)/h
            val raw=when(rotation) {
                90 -> v to (1-u)
                180 -> (1-u) to (1-v)
                270 -> (1-v) to u
                else -> u to v
            }
            val xx=(raw.first*iw).toInt().coerceIn(0,iw-1)
            val yy=(raw.second*ih).toInt().coerceIn(0,ih-1)
            val pos=base+yy*plane.rowStride+xx*plane.pixelStride
            a[y*w+x]=if(pos<buf.limit()) buf.get(pos).toInt() and 255 else 0
        }
        if(resetRequested) { prev=null; resetRequested=false }
        val old=prev
        var brightness=0.0; var sharp=0.0
        for(y in 1 until h-1) for(x in 1 until w-1) {
            val i=y*w+x; brightness+=a[i]
            sharp+=abs(4*a[i]-a[i-1]-a[i+1]-a[i-w]-a[i+w])
        }
        val denom=(w-2.0)*(h-2)
        var speed=0.0; var quality=0.0; var cameraShift=0.0
        if(old!=null) {
            // Translation-only background compensation using border samples.
            var gx=0; var gy=0; var gc=Double.MAX_VALUE
            for(dy in -3..3) for(dx in -3..3) {
                var cost=0.0; var n=0
                for(y in 5 until h-5 step 5) for(x in 5 until w-5 step 5) {
                    if(x>w*.2 && x<w*.8 && y>h*.2 && y<h*.8) continue
                    cost+=abs(old[y*w+x]-a[(y+dy)*w+x+dx]); n++
                }
                cost=cost/n.coerceAtLeast(1)+(dx*dx+dy*dy)*.35
                if(cost<gc) { gc=cost; gx=dx; gy=dy }
            }
            cameraShift=hypot(gx.toDouble(),gy.toDouble())
            val cx=(centerX*w).toInt(); val cy=(centerY*h).toInt()
            var bx=0; var by=0; var best=Double.MAX_VALUE
            for(dy in -8..8) for(dx in -8..8) {
                if(cx+dx-10<0 || cx+dx+10>=w || cy+dy-10<0 || cy+dy+10>=h) continue
                var cost=0.0
                for(py in -10..10 step 2) for(px in -10..10 step 2)
                    cost+=abs(old[(cy+py)*w+cx+px]-a[(cy+py+dy)*w+cx+px+dx])
                cost=cost/121+(dx*dx+dy*dy)*.07
                if(cost<best) { best=cost; bx=dx; by=dy }
            }
            quality=(1-best/75).coerceIn(0.0,1.0)
            if(quality>.2) {
                centerX=(centerX+bx.toFloat()/w).coerceIn(.16f,.84f)
                centerY=(centerY+by.toFloat()/h).coerceIn(.16f,.84f)
                speed=hypot((bx-gx).toDouble(),(by-gy).toDouble())
            }
        }
        prev=a
        return MotionFrame(received,speed,quality,brightness/denom,sharp/denom,centerX,centerY,aspect,
            image.imageInfo.timestamp,cameraShift,(System.nanoTime()-received)/1e6,iw,ih)
    }
}

class RoundFeatures {
    private val frames=ArrayList<MotionFrame>()
    fun add(f: MotionFrame) { frames.add(f) }
    fun samples(): List<MotionFrame> = frames.toList()
    fun visualReason(): String {
        if(frames.size<4) return "LOW_VISUAL_QUALITY"
        val reasons=frames.map { QualityRules.visual(it.brightness,it.sharpness,it.quality,it.cameraShift) }
        if(reasons.count { it=="OK" } >= frames.size*.7) return "OK"
        return reasons.filter { it!="OK" }.groupingBy { it }.eachCount().maxByOrNull { it.value }?.key ?: "LOW_VISUAL_QUALITY"
    }
    fun cameraMotion(): Double = if(frames.isEmpty()) 0.0 else frames.map { it.cameraShift }.average()
    fun timing(): Map<String,Any> {
        if(frames.isEmpty()) return emptyMap()
        val gaps=frames.zipWithNext { a,b -> (b.cameraNs-a.cameraNs)/1e6 }.filter { it>0 }
        val hostGaps=frames.zipWithNext { a,b -> (b.ns-a.ns)/1e6 }.filter { it>0 }
        return mapOf("frames" to frames.size,"first_host_ns" to frames.first().ns,
            "last_host_ns" to frames.last().ns,"first_camera_ns" to frames.first().cameraNs,
            "last_camera_ns" to frames.last().cameraNs,
            "mean_camera_interval_ms" to (if(gaps.isEmpty()) 0.0 else gaps.average()),
            "max_host_gap_ms" to (hostGaps.maxOrNull() ?: 0.0),
            "mean_processing_ms" to frames.map { it.processingMs }.average())
    }
    fun vector(duration: Double, audio: AudioSummary): DoubleArray {
        val n=frames.size.coerceAtLeast(1)
        val mean=frames.sumOf { it.speed }/n
        val std=sqrt(frames.sumOf { (it.speed-mean).pow(2) }/n)
        val base=doubleArrayOf(duration,mean,frames.maxOfOrNull { it.speed }?:0.0,std,
            frames.sumOf { it.quality }/n,frames.sumOf { it.brightness }/n,
            frames.sumOf { it.sharpness }/n,audio.rms,audio.peak,audio.centroid,audio.flux,
            audio.filteredOnsets/duration.coerceAtLeast(.01),audio.interval,audio.snr)
        return base+audio.mfcc
    }
}
