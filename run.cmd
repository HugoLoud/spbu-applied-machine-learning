@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto ready
py -3.12 -m venv .venv
if errorlevel 1 goto failed
:ready
set "PY=.venv\Scripts\python.exe"
if exist ".venv\hw1-ready" goto menu
"%PY%" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo ok > ".venv\hw1-ready"
:menu
echo 1. Quick offline check on synthetic data
echo 2. Train or resume both models on STL-10
echo 3. Evaluate locally trained models on STL-10
echo 4. Exit
choice /c 1234 /n /m "Choose [1-4]: "
if errorlevel 4 exit /b 0
if errorlevel 3 goto evaluate
if errorlevel 2 goto train
"%PY%" -m unittest discover -s tests -v
if errorlevel 1 goto failed
"%PY%" -m hw1.train --smoke
goto finish
:train
"%PY%" -m hw1.train
goto finish
:evaluate
for %%M in (mobilenet_v3_small shufflenet_v2_x0_5) do (
    if not exist "runs\stl10\%%M\best.pt" (
        echo Missing weights for %%M. Run option 2 first.
        goto menu
    )
)
"%PY%" -m hw1.check
:finish
if errorlevel 1 goto failed
echo Done.
pause
goto menu
:failed
echo Check the error above. See README.md for manual setup.
pause
exit /b 1
