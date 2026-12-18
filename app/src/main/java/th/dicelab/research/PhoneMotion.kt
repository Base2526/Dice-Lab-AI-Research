package th.dicelab.research

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import kotlin.math.*

data class PhoneMotionSummary(
    val accelerationSamples: Int=0, val gyroSamples: Int=0,
    val accelerationRms: Double=0.0, val gyroRms: Double=0.0,
    val firstHostNs: Long?=null, val lastHostNs: Long?=null,
    val linearAcceleration: Boolean=false
) {
    val excessive get()=(accelerationSamples>=5 && accelerationRms>4.0) ||
        (gyroSamples>=5 && gyroRms>1.5)
}

/** Phone motion describes the camera device, never a sensor inside the cup. */
class PhoneMotion(context: Context) : SensorEventListener {
    private val manager=context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val linear=manager.getDefaultSensor(Sensor.TYPE_LINEAR_ACCELERATION)
    private val accel=linear ?: manager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
    private val gyro=manager.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private var active=false
    private var collecting=false
    private var aCount=0; private var gCount=0
    private var aEnergy=0.0; private var gEnergy=0.0
    private var first: Long?=null; private var last: Long?=null
    private var offset=0L
    private val gravity=DoubleArray(3)
    fun start() {
        if(active) return
        offset=android.os.SystemClock.elapsedRealtimeNanos()-System.nanoTime()
        var registered=false
        accel?.let { registered=manager.registerListener(this,it,SensorManager.SENSOR_DELAY_GAME) || registered }
        gyro?.let { registered=manager.registerListener(this,it,SensorManager.SENSOR_DELAY_GAME) || registered }
        active=registered; gravity.fill(0.0)
    }
    fun begin() {
        aCount=0; gCount=0; aEnergy=0.0; gEnergy=0.0; first=null; last=null
        collecting=active
    }
    fun end(): PhoneMotionSummary {
        collecting=false
        return PhoneMotionSummary(aCount,gCount,if(aCount>0) sqrt(aEnergy/aCount) else 0.0,
            if(gCount>0) sqrt(gEnergy/gCount) else 0.0,first,last,linear!=null)
    }
    fun stop() {
        manager.unregisterListener(this); active=false; collecting=false
        aCount=0; gCount=0; aEnergy=0.0; gEnergy=0.0; first=null; last=null
    }
    override fun onSensorChanged(event: SensorEvent) {
        if(!collecting || event.values.size<3) return
        val t=event.timestamp-offset
        if(first==null) first=t
        last=t
        when(event.sensor.type) {
            Sensor.TYPE_GYROSCOPE -> {
                gEnergy+=(0..2).sumOf { event.values[it].toDouble().pow(2) }; gCount++
            }
            Sensor.TYPE_LINEAR_ACCELERATION, Sensor.TYPE_ACCELEROMETER -> {
                var energy=0.0
                for(i in 0..2) {
                    val v=event.values[i].toDouble()
                    if(event.sensor.type==Sensor.TYPE_ACCELEROMETER) {
                        gravity[i]=if(aCount==0) v else .9*gravity[i]+.1*v
                        energy+=(v-gravity[i]).pow(2)
                    } else energy+=v*v
                }
                aEnergy+=energy; aCount++
            }
        }
    }
    override fun onAccuracyChanged(sensor: Sensor?,accuracy: Int) {}
}
