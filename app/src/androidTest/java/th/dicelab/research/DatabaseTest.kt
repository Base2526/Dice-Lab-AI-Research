package th.dicelab.research

import androidx.room.Room
import androidx.test.platform.app.InstrumentationRegistry
import androidx.test.ext.junit.runners.AndroidJUnit4
import kotlinx.coroutines.runBlocking
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class DatabaseTest {
    @Test fun lockedRoundPersistsBeforeTruth() = runBlocking {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        val db=Room.inMemoryDatabaseBuilder(context,LabDatabase::class.java).build()
        try {
            val r=RoundRecord("id","session",1,10,20,21,featuresJson="[]",
                hypothesisNumber=4,qualityOk=false,status="SKIP")
            db.rounds().insert(r)
            val locked=db.rounds().all().single()
            assertNull(locked.truthJson)
            db.rounds().update(locked.copy(revealedNs=30,truthJson="[1,4,6]",
                auditJson="[{\"at_epoch_ms\":123}]"))
            assertEquals("[1,4,6]",db.rounds().all().single().truthJson)
            assertEquals("[{\"at_epoch_ms\":123}]",db.rounds().all().single().auditJson)
        } finally { db.close() }
    }
    @Test fun upgradesLegacyDatabases() = runBlocking {
        val context=InstrumentationRegistry.getInstrumentation().targetContext
        for(version in 1..2) {
            val name="migration-test-${java.util.UUID.randomUUID()}.db"
            val file=context.getDatabasePath(name)
            file.parentFile?.mkdirs()
            val old=android.database.sqlite.SQLiteDatabase.openOrCreateDatabase(file,null)
            try {
                val env=if(version==2) ", `environmentJson` TEXT NOT NULL DEFAULT '{}'" else ""
                old.execSQL("CREATE TABLE IF NOT EXISTS `rounds` (" +
                    "`id` TEXT NOT NULL, `session` TEXT NOT NULL, `indexInSession` INTEGER NOT NULL, " +
                    "`startedNs` INTEGER NOT NULL, `stoppedNs` INTEGER NOT NULL, `lockedNs` INTEGER NOT NULL, " +
                    "`revealedNs` INTEGER, `featuresJson` TEXT NOT NULL, `featureVersion` TEXT NOT NULL, " +
                    "`selectedNumber` INTEGER, `hypothesisNumber` INTEGER NOT NULL, `probability` REAL, " +
                    "`countProbJson` TEXT, `modelVersion` TEXT NOT NULL, `qualityOk` INTEGER NOT NULL, " +
                    "`status` TEXT NOT NULL, `truthJson` TEXT, `demo` INTEGER NOT NULL, `mediaPrefix` TEXT" +
                    env + ", PRIMARY KEY(`id`))")
                old.execSQL("INSERT INTO rounds (id,session,indexInSession,startedNs,stoppedNs,lockedNs," +
                    "featuresJson,featureVersion,hypothesisNumber,modelVersion,qualityOk,status,demo) " +
                    "VALUES ('legacy','s',1,10,20,21,'[]','motion-audio-v1',4,'none',0,'SKIP',0)")
                old.version=version
            } finally { old.close() }
            val upgraded=Room.databaseBuilder(context,LabDatabase::class.java,name)
                .addMigrations(MIGRATION_1_2,MIGRATION_2_3).build()
            try {
                val row=upgraded.rounds().all().single()
                assertEquals("legacy",row.id)
                assertEquals("{}",row.environmentJson)
                assertEquals("[]",row.auditJson)
            } finally { upgraded.close(); context.deleteDatabase(name) }
        }
    }

}
