from abc import ABC, abstractmethod
import logging
class BaseAgent(ABC):

    def __init__(self):
        self.state = {}

    @abstractmethod
    def perceive(self, input_data):
        """Process and interpret data"""
        pass

    @abstractmethod
    def decide(self):
        """Apply decision logic based on perceived data"""
        pass

    @abstractmethod
    def act(self):
        """Produce an action based on the decision"""
        pass

    def run(self, input_data):
        """Standard execution pipeline perceive -> decide -> act"""
        logging.info(f"{self.__class__.__name__} starting")
        self.state.clear()

        self.perceive(input_data)

        self.decide()

        result = self.act()
        logging.info(f"{self.__class__.__name__} finished")
        return result