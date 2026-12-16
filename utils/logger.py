import logging
import sys
import os

def get_logger(name: str, log_file: str = "amprade.log") -> logging.Logger:
    logger = logging.getLogger(name)
    
    # avoid duplicate handlers
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        try:
            fh = logging.FileHandler(log_file)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
        except Exception as e:
            print(f"Failed to setup file logger: {e}")

    logger.propagate = False
            
    return logger
