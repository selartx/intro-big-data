"""Environment setup: Java, PySpark and helper packages; the Spark session."""
import os
import re
import shutil
import subprocess
import sys


def java_major():
    """Return the major version of the installed Java (None if Java is missing)."""
    try:
        out = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr
        m = re.search(r'version "(\d+)(?:\.(\d+))?', out)
        v = int(m.group(1))
        return int(m.group(2)) if v == 1 else v
    except Exception:
        return None


def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def ensure_dependencies():
    """Install missing packages. On Colab/Kaggle, install OpenJDK 17 if Java is missing."""
    jv = java_major()
    if jv is None:
        if sys.platform.startswith("linux") and shutil.which("apt-get"):
            # Colab / Kaggle: install Java automatically
            print("Java not found, installing OpenJDK 17 (1-2 minutes)...")
            subprocess.run("apt-get -qq update && apt-get -qq install -y openjdk-17-jdk-headless > /dev/null",
                           shell=True)
            os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
            jv = java_major()
        if jv is None:
            raise RuntimeError(
                "Java not found. Spark needs Java 17 or newer.\n"
                "  Windows: run 'winget install Microsoft.OpenJDK.17' in PowerShell, then fully restart "
                "Jupyter/VS Code.\n"
                "  macOS:   'brew install openjdk@17'\n"
                "  Easiest: open the notebook in Google Colab, where everything is installed automatically.")
    try:
        import pyspark  # noqa: F401
    except ImportError:
        print("Installing PySpark (about 300 MB, this can take a few minutes)...")
        _pip("pyspark" if jv >= 17 else "pyspark==3.5.5")   # PySpark 4 requires Java 17
    if sys.platform.startswith("win") and not os.environ.get("HADOOP_HOME"):
        print("WARNING: on Windows, Spark needs winutils.exe and HADOOP_HOME to write files. "
              "Without them the Parquet and streaming steps may fail. If so, please use Colab.")
    for mod, pkg in [("pyvis", "pyvis"), ("pyarrow", "pyarrow"), ("plotly", "plotly"),
                     ("networkx", "networkx"), ("sklearn", "scikit-learn"), ("scipy", "scipy")]:
        try:
            __import__(mod)
        except ImportError:
            _pip(pkg)
    import pyspark
    print("PySpark", pyspark.__version__, "| Java", java_major())


def driver_mem_gb():
    """60% of the machine's RAM, at least 1 GB and at most 8 GB."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, AttributeError, OSError):
        total = 8
    return max(1, min(8, int(total * 0.6)))


def get_spark(app="RockMetalEvolution"):
    """Start (or reuse) a local Spark session using all CPU cores."""
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder
             .appName(app)
             .master("local[*]")
             .config("spark.driver.memory", f"{driver_mem_gb()}g")
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    print("Spark", spark.version, "| driver memory:", spark.conf.get("spark.driver.memory"))
    return spark
