# src/agents/allocation_agent.py

from src.agents.base_agent import BaseAgent

class AllocationAgent(BaseAgent):

    def perceive(self, input_data):
        """
        input_data = {
            "ranked_products": list,
            "budget": float
        }
        """
        self.state.update(input_data)

    def decide(self):
        remaining_budget = self.state["budget"]
        allocation = []

        for product in self.state["ranked_products"]:
            cost = product["unit_cost"]
            max_qty = product["predicted_quantity"]

            affordable_qty = min(
                max_qty,
                remaining_budget // cost
            )

            if affordable_qty > 0:
                allocation.append({
                    "product_id": product["product_id"],
                    "allocated_quantity": int(affordable_qty)
                })

                remaining_budget -= affordable_qty * cost

        self.state["allocation"] = allocation

    def act(self):
        return self.state["allocation"]