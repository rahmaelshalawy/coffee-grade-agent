# Step 4: run the agent on the images in new_beans/
from agent import CoffeeGradeAgent

if __name__ == "__main__":
    agent = CoffeeGradeAgent()
    agent.run()
    print("\n".join(agent.log))
