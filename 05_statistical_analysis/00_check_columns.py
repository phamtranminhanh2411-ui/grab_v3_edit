import glob
import pandas as pd

files = glob.glob("01_data_protocol/**/*.xlsx", recursive=True) + glob.glob("01_data_protocol/**/*.csv", recursive=True)
if not files:
    files = glob.glob("*.xlsx") + glob.glob("*.csv")

print("Các file tìm thấy:", files)

for f in files:
    print("\n" + "=" * 50)
    print("File:", f)
    if f.endswith(".xlsx"):
        xls = pd.ExcelFile(f)
        print("Danh sách sheet:", xls.sheet_names)
        for sheet in xls.sheet_names:
            df = pd.read_excel(f, sheet_name=sheet, nrows=5)
            print(f"\n--- Sheet: {sheet} ({len(df.columns)} cột) ---")
            print(list(df.columns))
    else:
        df = pd.read_csv(f, nrows=5)
        print(f"Tổng số cột: {len(df.columns)}")
        print(list(df.columns))
