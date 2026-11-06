# Solvent Optimiser

Find solvent blends whose combined properties match a target.

## Running the app (Windows and Mac)

You don't need to install Python, use the command line, or use git.

1. On the GitHub page, click the green **Code** button, then **Download ZIP**.
2. **Unzip it.** Right-click the zip and choose "Extract All" on Windows, or double-click it on a Mac. Don't run the launcher from inside the zip. On Windows, [unblock the zip first](#windows) or the launcher will be blocked.
3. Open the unzipped folder and double-click the launcher for your computer:
   - **Windows:** `Run Solvent Optimiser.bat`
   - **Mac:** `Run Solvent Optimiser.command`
4. A window opens and, after a short wait, the app opens in your web browser.

To stop the app, close that window. To run it again, double-click the same file.

### The first launch is slow

The first time, the launcher downloads what the app needs, a few hundred MB in total. This needs an internet connection and can take several minutes. Later launches start in seconds and work offline.

Everything is stored inside the app's folder (in the hidden `.runtime` and `.venv` folders). Nothing is installed on your computer elsewhere, and your existing Python is not used or changed. To uninstall, delete the folder.

### If your computer blocks the launcher

Windows and macOS both mark files downloaded from the internet as untrusted, and everything you unzip inherits that mark. The launcher is a plain text script you can open and read, but your computer doesn't know that, so it may refuse to run it the first time. This is expected and takes a minute to fix.

#### Windows

You may see "This file was blocked because files of this type from the internet can be dangerous", or a blue "Windows protected your PC" box.

- **Best: unblock the zip before unzipping it.** Right-click the downloaded `.zip` file, choose **Properties**, tick **Unblock** at the bottom of the General tab, click **OK**, and then unzip it.
- **Already unzipped?** Right-click `Run Solvent Optimiser.bat`, choose **Properties**, tick **Unblock**, and click **OK**.
- **Blue "Windows protected your PC" box:** click **More info**, then **Run anyway**.
- **No Unblock tickbox?** Open PowerShell in the unzipped folder (in File Explorer, click the address bar, type `powershell` and press Enter) and run: `Get-ChildItem -Recurse | Unblock-File`
- **Still blocked?** On a work computer, your IT department may stop downloaded scripts from running. You'll need to ask them to allow it.

#### Mac

You may see "cannot be opened because it is from an unidentified developer" or "Apple could not verify it is free of malware".

- **Try this first:** Control-click (or right-click) `Run Solvent Optimiser.command`, choose **Open**, then click **Open** again. You only need to do this once.
- **If there is no Open button (newer macOS versions):** double-click the file once and dismiss the message. Then open **System Settings**, then **Privacy & Security**, scroll down to the Security section, click **Open Anyway** next to the message about the launcher, and confirm.
- **Alternative using Terminal:** open the Terminal app, type `xattr -dr com.apple.quarantine ` (with a space at the end), drag the unzipped folder into the Terminal window, and press Enter. Then double-click the launcher as normal.
- **"Permission denied":** the file lost its permission to run when it was unzipped. In Terminal, type `chmod +x ` (with a space at the end), drag `Run Solvent Optimiser.command` into the window, and press Enter.

### If something goes wrong

- **"Download failed":** check your internet connection and double-click the launcher again.
- **The browser doesn't open:** look in the launcher window for a line like `Local URL: http://localhost:8501` and paste that address into your browser.
- **Still stuck:** delete the hidden `.runtime` and `.venv` folders inside the app folder, then run the launcher again. It will download everything fresh.
