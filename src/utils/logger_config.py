import logging
from datetime import datetime
from pathlib import Path

class GetLogger():
    def __init__(self,logger_name:str,LOG_DIR:str="logs",file_path:str="project_pipeline",level:int=logging.DEBUG,file_level:int=logging.INFO,console_level:int=logging.INFO):
        self.logger_name=Path(logger_name).stem
        project_root=Path(__file__).resolve().parents[2]
        self.LOG_DIR=project_root/LOG_DIR
        self.file_path=file_path
        self.level=level
        self.file_level=file_level
        self.console_level=console_level
        self.timestamp=datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.log_file_path=self.LOG_DIR/f"{self.file_path}_{self.timestamp}.log"
        self.create_log_directory()

    def create_log_directory(self):
        try:
            self.LOG_DIR.mkdir(parents=True,exist_ok=True)
        except Exception as Error:
            raise OSError(f"Failed to create log directory '{self.LOG_DIR}':{Error}")

    def _file_handler_exists(self,logger):
        for handler in logger.handlers:
            if isinstance(handler,logging.FileHandler):
                if Path(getattr(handler,"baseFilename",""))==self.log_file_path:
                    return True
        return False

    def _stream_handler_exists(self,logger):
        for handler in logger.handlers:
            if isinstance(handler,logging.StreamHandler) and not isinstance(handler,logging.FileHandler):
                return True
        return False

    def get_logger(self):
        logger=logging.getLogger(self.logger_name)
        logger.setLevel(self.level)
        logger.propagate=False
        formatter=logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

        if not self._file_handler_exists(logger):
            file_handler=logging.FileHandler(self.log_file_path,encoding="utf-8")
            file_handler.setLevel(self.file_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

        if not self._stream_handler_exists(logger):
            console_handler=logging.StreamHandler()
            console_handler.setLevel(self.console_level)
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)

        return logger
