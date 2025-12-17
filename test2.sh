echo "Starting parameter sweep tests..."

python3 run2.py --kappa --num-tests 100 --batch-size 100 --workers 20 --no-gpu > log/kappa.log
python3 run2.py --alpha --num-tests 100 --batch-size 100 --workers 20 --no-gpu > log/alpha.log
python3 run2.py --beta --num-tests 100 --batch-size 100 --workers 20 --no-gpu > log/beta.log
python3 run2.py --C --num-tests 100 --batch-size 100 --workers 20 --no-gpu > log/C.log
python3 run2.py --a --num-tests 100 --batch-size 100 --workers 20 --no-gpu > log/a.log
python3 run2.py --b --num-tests 100 --batch-size 100 --workers 20 --no-gpu > log/b.log

echo "Parameter sweep tests completed."