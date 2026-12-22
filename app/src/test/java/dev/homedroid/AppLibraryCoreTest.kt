package dev.homedroid

import org.junit.Assert.*
import org.junit.Test
import java.io.File

class AppLibraryCoreTest {
    @Test fun searchByNameOrIdWithinActiveGroup() {
        fun matches(query: String, installed: Boolean, filter: Int) =
            AppLibraryCore.matches("Home Assistant", "homeassistant", query, installed, filter)

        assertTrue(matches("", false, 0))
        assertTrue(matches("ME ASS", true, 1))
        assertTrue(matches("HOMEASS", false, 2))
        assertFalse(matches("home", false, 1))
        assertFalse(matches("home", true, 2))
        assertFalse(matches("server", true, 0))
    }
}

    @Test fun sharedServiceLibrariesUseTheSameAlpineDefaultAsSingleServiceModules() {
        val alpine = File("/phone/alpine")
        val appData = File("/phone/appdata/navidrome")
        assertEquals(
            File(alpine, "media"),
            AppLibraryCore.defaultDirectory(true, true, "/media", alpine, appData),
        )
        assertEquals(
            File(alpine, "media"),
            AppLibraryCore.defaultDirectory(false, true, "/media", alpine, appData),
        )
    }

    @Test fun unsharedServiceLibrariesStayInTheirPrivateAppDataDirectory() {
        val alpine = File("/phone/alpine")
        val appData = File("/phone/appdata/app")
        assertEquals(
            File(appData, "storage"),
            AppLibraryCore.defaultDirectory(true, false, "/downloads", alpine, appData),
        )
    }
