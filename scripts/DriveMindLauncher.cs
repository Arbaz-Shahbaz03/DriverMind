using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

namespace DriveMindLauncher
{
    internal static class Program
    {
        [STAThread]
        private static int Main(string[] args)
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string pythonw = Path.Combine(baseDir, ".venv", "Scripts", "pythonw.exe");
            string simMain = Path.Combine(baseDir, "simulator", "main.py");

            if (!File.Exists(pythonw))
            {
                MessageBox.Show(
                    "Could not find the DriveMind Python environment:\n" + pythonw +
                    "\n\nRun DriveMind.exe from the DriveMind project folder (or create a shortcut to it).",
                    "DriveMind — Environment Not Found",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            if (!File.Exists(simMain))
            {
                MessageBox.Show(
                    "Could not find simulator\\main.py in:\n" + baseDir,
                    "DriveMind — Project Files Missing",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }

            string simArgs = args.Length > 0
                ? "-m simulator.main " + string.Join(" ", args)
                : "-m simulator.main --render --dashboard --checkpoint models/checkpoints/ann_v3_strong_weights.pt --scenario slow_leader --steps 300 --save-log";

            var psi = new ProcessStartInfo
            {
                FileName = pythonw,
                Arguments = simArgs,
                WorkingDirectory = baseDir,
                UseShellExecute = false,
                CreateNoWindow = true
            };

            try
            {
                Process proc = Process.Start(psi);
                if (args.Length > 0 && proc != null)
                {
                    proc.WaitForExit();
                    return proc.ExitCode;
                }
                return 0;
            }
            catch (Exception ex)
            {
                string logDir = Path.Combine(baseDir, "outputs", "logs");
                Directory.CreateDirectory(logDir);
                File.AppendAllText(
                    Path.Combine(logDir, "launcher_error.log"),
                    DateTime.Now.ToString("s") + " | " + ex.ToString() + Environment.NewLine
                );
                MessageBox.Show(
                    "Failed to launch DriveMind:\n" + ex.Message,
                    "DriveMind — Launch Error",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Error
                );
                return 1;
            }
        }
    }
}
