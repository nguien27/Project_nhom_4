@echo off
cd D:\Mon_hoc\ML\BaoCaoMonHoc\Project_Nhom4>
call venv310\Scripts\activate
uvicorn web.main:app --host 0.0.0.0 --port 8000 --reload
