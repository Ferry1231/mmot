from campaign import parallel, save
from continuous_lift import solve_bin

if __name__ == "__main__":
    rows = list(parallel(solve_bin, [(3, 6, i, "huber", 4) for i in range(6)], 6))
    save(rows, "continuous_lift_huber_g4.csv")
