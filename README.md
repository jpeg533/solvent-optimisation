# Solvent Optimiser

Find solvent blends whose combined properties match a target.

## Running the app (Windows and Mac)

You don't need to install Python, use the command line, or use git.

1. On the GitHub page, click the green **Code** button, then **Download ZIP**.
2. **Unzip it.** Right-click the zip and choose "Extract All" on Windows, or double-click it on a Mac. Don't run the launcher from inside the zip.
3. Open the unzipped folder and double-click the launcher for your computer:
   - **Windows:** `Run Solvent Optimiser.bat`
   - **Mac:** `Run Solvent Optimiser.command`
4. A window opens and, after a short wait, the app opens in your web browser.

To stop the app, close that window. To run it again, double-click the same file.

### The first launch is slow

The first time, the launcher downloads what the app needs, a few hundred MB in total. This needs an internet connection and can take several minutes. Later launches start in seconds and work offline.

Everything is stored inside the app's folder (in the hidden `.runtime` and `.venv` folders). Nothing is installed on your computer elsewhere, and your existing Python is not used or changed. To uninstall, delete the folder.

### If your computer warns you

- **Windows: "Windows protected your PC".** Click **More info**, then **Run anyway**. This appears because the file was downloaded from the internet.
- **Mac: "cannot be opened because it is from an unidentified developer".** Right-click (or Control-click) `Run Solvent Optimiser.command`, choose **Open**, then click **Open** again. You only need to do this once.

### If something goes wrong

- **"Download failed":** check your internet connection and double-click the launcher again.
- **The browser doesn't open:** look in the launcher window for a line like `Local URL: http://localhost:8501` and paste that address into your browser.
- **Still stuck:** delete the hidden `.runtime` and `.venv` folders inside the app folder, then run the launcher again. It will download everything fresh.
