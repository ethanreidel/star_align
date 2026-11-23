import numpy as np
import functools
import inspect
import time

def debug_numpy(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.monotonic()
        current_frame = inspect.currentframe()
        
        caller_frame = current_frame.f_back #prev frame, need this because it will inspect wrapper function
        
        for key, val in caller_frame.f_locals.items():
            if type(val) == np.ndarray:
                print(f"{key}: shape: {val.shape}, dtype: {val.dtype}, min: {val.min()}, max: {val.max()}, mean: {val.mean()}")
        end = time.monotonic()
        #print(end-start)
        print("" * 2)
        return func(*args, **kwargs)
    return wrapper
        