from mesa import Model, DataCollector
from mesa.space import MultiGrid
from agent import HealthState, PersonAgent
from intervention import MaskUse, Distancing, Vaccination

class SchoolModel(Model):
    """
    School epidemic model with SEIR.
    
    The model represents an isolated school with 1-3 classrooms where disease spreads through:
    1. Within-class spatial contacts (distance-based, infection_radius)
    2. Between-class mixing events (probabilistic, cross_class_mixing_rate)
    
    SEIR Parameters:
    - beta: Infection rate per contact
    - gamma: Recovery rate, where 1/gamma = mean infectious period
    - sigma: Exposed -> Infectious rate, implemented as 1/incubation_days
    """
    def __init__(
        self,
        students_per_class=20,
        num_classes=3,
        beta=0.08,
        gamma=0.1,
        incubation_days=2,
        initial_infected=2,
        cross_class_mixing_rate=0.05,
        seed=47,
        # Intervention parameters
        vaccination_rate=0.0,
        vaccine_efficacy=0.7,
        infection_radius_cells=2,
        masks_start_day=0,
        masks_protection=0.7,
        distancing_start_day=0,
        distancing_reduction=0.5,
        vaccination_campaign_start_day=0,
        vaccination_daily_coverage=0.25,
    ):
       
        super().__init__(seed=seed)
        if num_classes not in [1, 2, 3]:
            raise ValueError("num_classes must be 1, 2, or 3")
        
        self.num_classes = num_classes
        self.students_per_class = students_per_class
        self.num_students = students_per_class * num_classes

        # SEIR parameters
        self.beta = beta
        self.gamma = gamma
        self.incubation_time = incubation_days
        self.recovery_time = 1.0 / gamma if gamma > 0 else float("inf")

        # Intervention parameters
        self.vaccination_rate = vaccination_rate
        self.vaccine_efficacy = vaccine_efficacy
        self.infection_radius_cells = infection_radius_cells
        self.cross_class_mixing_rate = cross_class_mixing_rate

        self.current_step = 0
        self.interventions = []
        # Create grid: num_classes * 10 wide, 10 tall
        self.grid = MultiGrid(num_classes * 10, 10, torus=False)

        # Define classroom regions
        self.classroom_regions = {}
        for i in range(num_classes):
            self.classroom_regions[i] = {
                "x_min": i * 10,       
                "x_max": i * 10 + 8,     
                "name": f"Class {chr(65 + i)}",
            }
        # Create and place agents
        agent_id = 1
        all_agents = []
        for class_id in range(num_classes):
            region = self.classroom_regions[class_id]
            classroom_positions = [
                (x, y)
                for x in range(region["x_min"], region["x_max"] + 1)
                for y in range(10)
            ]
            # Randomly select positions for students
            chosen_positions = self.random.sample(classroom_positions, students_per_class)

            for x, y in chosen_positions:
                vaccinated = self.random.random() < self.vaccination_rate
                agent = PersonAgent(
                    self,
                    agent_id=agent_id,
                    vaccinated=vaccinated,
                    classroom_id=class_id,
                )
                self.grid.place_agent(agent, (x, y))
                all_agents.append(agent)
                agent_id += 1
        # Randomly infect initial_infected agents across all classrooms
        if initial_infected > self.num_students:
            raise ValueError(
                f"initial_infected ({initial_infected}) cannot exceed "
                f"total students ({self.num_students})"
            )
    
        initial_infected_agents = self.random.sample(all_agents, initial_infected)
        for agent in initial_infected_agents:
            agent.health = HealthState.INFECTIOUS
            agent.infected_at = 0
        # Data collection
        model_reporters = {
            "Susceptible": lambda m: m.count_state(HealthState.SUSCEPTIBLE),
            "Exposed": lambda m: m.count_state(HealthState.EXPOSED),
            "Infectious": lambda m: m.count_state(HealthState.INFECTIOUS),
            "Recovered": lambda m: m.count_state(HealthState.RECOVERED),
        }

        for i in range(num_classes):
            class_name = f"Class_{chr(65 + i)}_Infected"
            model_reporters[class_name] = (
                lambda m, cid=i: m.count_class_infected(cid)
            )

        self.datacollector = DataCollector(
            model_reporters=model_reporters,
            agent_reporters={
                "AgentID": lambda a: a.agent_id if isinstance(a, PersonAgent) else None,
                "Health": lambda a: a.health.value if isinstance(a, PersonAgent) else None,
                "ClassroomID": lambda a: a.classroom_id if isinstance(a, PersonAgent) else None,
                "X": lambda a: a.pos[0] if isinstance(a, PersonAgent) and a.pos else None,
                "Y": lambda a: a.pos[1] if isinstance(a, PersonAgent) and a.pos else None,
            },
        )

        self.datacollector.collect(self)
        self.running = True
        if masks_start_day > 0:
            self.add_intervention(MaskUse(start_day=masks_start_day, end_day=100, protection_factor=masks_protection))
        
        if distancing_start_day > 0:
            self.add_intervention(Distancing(start_day=distancing_start_day, end_day=100, reduction_factor=distancing_reduction))

        if vaccination_campaign_start_day > 0:
            self.add_intervention(Vaccination(start_day=vaccination_campaign_start_day, end_day=100, 
                                             daily_coverage=vaccination_daily_coverage, efficacy=vaccine_efficacy))
    def count_class_infected(self, class_id):
        """
        Count cumulative infections in a classroom.
        """
        return sum(
            1
            for agent in self.agents
            if isinstance(agent, PersonAgent)
            and agent.classroom_id == class_id
            and agent.health
            in [HealthState.EXPOSED, HealthState.INFECTIOUS, HealthState.RECOVERED]
        )

    def get_classroom_bounds(self, class_id):
        """Return x-coordinate bounds for a classroom"""
        region = self.classroom_regions[class_id]
        return region["x_min"], region["x_max"]

    def step(self):
        """Execute one model timestep (1 day)"""
        self.current_step += 1


        for intervention in self.interventions:
            if hasattr(intervention, 'apply_daily'):
                intervention.apply_daily(self)

        # Each agent steps in random order
        self.agents.shuffle_do("step")
        self._apply_cross_class_mixing()
        self.datacollector.collect(self)
        # Stop if outbreak has ended
        if (
            self.count_state(HealthState.INFECTIOUS) == 0
            and self.count_state(HealthState.EXPOSED) == 0
        ):
            self.running = False

    def _apply_cross_class_mixing(self):
        """
        Model mixing between classes.
        
        Each susceptible has cross_class_mixing_rate probability of contact
        with each infectious student from other classrooms. This represents
        random encounters in shared spaces (dining hall, hallways, dorms).
        """
        if self.num_classes == 1:
            return  
        
        susceptible_agents = [
            a for a in self.agents
            if isinstance(a, PersonAgent) and a.is_susceptible()
        ]

        infectious_agents = [
            a for a in self.agents
            if isinstance(a, PersonAgent) and a.is_infectious()
        ]

        if not infectious_agents:
            return

        for s_agent in susceptible_agents:
            # Get all infectious from OTHER classrooms
            other_class_infectious = [
                a for a in infectious_agents
                if a.classroom_id != s_agent.classroom_id
            ]
            
            # Each infectious has cross_class_mixing_rate chance of contact
            for inf_agent in other_class_infectious:
                if self.random.random() < self.cross_class_mixing_rate:
                    effective_beta = self.get_effective_beta()
                    if s_agent.vaccinated:
                        effective_beta *= (1 - self.vaccine_efficacy)

                    if self.random.random() < effective_beta:
                        s_agent.expose()
                        break

    def count_state(self, state):
        """Count agents in a specific health state"""
        return sum(
            1
            for agent in self.agents
            if isinstance(agent, PersonAgent) and agent.health == state
        )

    def get_effective_beta(self):
        """
        Calculate effective infection rate after applying interventions.
        """
        effective_beta = self.beta
        for intervention in self.interventions:
            effective_beta = intervention.modify_beta(effective_beta, self)
        # Clamp to range [0, 0.5] for safety
        effective_beta = max(0.0, min(effective_beta, 0.5))
        return effective_beta

    def add_intervention(self, intervention):
        """Add an intervention (Masks, Distancing) to the model"""
        self.interventions.append(intervention)

    def run_model(self, max_steps=100):
        """Run the model for a specified number of steps"""
        for _ in range(max_steps):
            if not self.running:
                break
            self.step()