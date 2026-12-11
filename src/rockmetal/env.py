"""Ortam kurulumu: Java, PySpark ve yardımcı paketler; Spark oturumu."""
import os
import re
import shutil
import subprocess
import sys


def java_major():
    """Kurulu Java'nın ana sürümünü döndürür (yoksa None)."""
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
    """Eksik paketleri kurar. Colab/Kaggle'da Java yoksa OpenJDK 17 kurar."""
    jv = java_major()
    if jv is None:
        if sys.platform.startswith("linux") and shutil.which("apt-get"):
            # Colab / Kaggle: Java'yı otomatik kur
            print("Java bulunamadı, OpenJDK 17 kuruluyor (1-2 dakika)...")
            subprocess.run("apt-get -qq update && apt-get -qq install -y openjdk-17-jdk-headless > /dev/null",
                           shell=True)
            os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
            jv = java_major()
        if jv is None:
            raise RuntimeError(
                "Java bulunamadı. Spark'ın çalışması için Java 17 veya üstü gerekiyor.\n"
                "  Windows: PowerShell'de 'winget install Microsoft.OpenJDK.17' çalıştırın, sonra Jupyter/VS Code'u "
                "tamamen kapatıp yeniden açın.\n"
                "  macOS:   'brew install openjdk@17'\n"
                "  En kolayı: notebook'u Google Colab'da açın, orada her şey otomatik kurulur.")
    try:
        import pyspark  # noqa: F401
    except ImportError:
        print("PySpark kuruluyor (yaklaşık 300 MB, internet hızına göre birkaç dakika sürebilir)...")
        _pip("pyspark" if jv >= 17 else "pyspark==3.5.5")   # PySpark 4 için Java 17 şart
    if sys.platform.startswith("win") and not os.environ.get("HADOOP_HOME"):
        print("UYARI: Windows'ta Spark'ın dosya yazabilmesi için winutils.exe ve HADOOP_HOME gerekir. "
              "Bunlar yoksa Parquet yazma ve streaming adımları hata verebilir. Sorun yaşarsanız Colab'ı kullanın.")
    for mod, pkg in [("pyvis", "pyvis"), ("pyarrow", "pyarrow"), ("plotly", "plotly"),
                     ("networkx", "networkx"), ("sklearn", "scikit-learn"), ("scipy", "scipy")]:
        try:
            __import__(mod)
        except ImportError:
            _pip(pkg)
    import pyspark
    print("PySpark", pyspark.__version__, "| Java", java_major())


def driver_mem_gb():
    """Makinenin RAM'inin %60'ı, en az 1 en fazla 8 GB."""
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, AttributeError, OSError):
        total = 8
    return max(1, min(8, int(total * 0.6)))


def get_spark(app="RockMetalEvolution"):
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder
             .appName(app)
             .master("local[*]")
             .config("spark.driver.memory", f"{driver_mem_gb()}g")
             .config("spark.sql.shuffle.partitions", "16")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    print("Spark", spark.version, "| driver belleği:", spark.conf.get("spark.driver.memory"))
    return spark
