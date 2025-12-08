from mesa import Agent
from enum import Enum


class HealthState(Enum):
    SUSCEPTIBLE = 0
    EXPOSED = 1
    INFECTIOUS = 2
    RECOVERED = 3


class PersonAgent(Agent):
    """
    A student agent in the model.
    
    Implements SEIR:
    - S (Susceptible): Can be infected through contact with infectious agents
    - E (Exposed): Infected but not yet infectious (incubation period)
    - I (Infectious): Can transmit disease to susceptible agents
    - R (Recovered): Immune, cannot be reinfected
    """
    def __init__(self, model, agent_id,  vaccinated=False, pos=None, classroom_id=0):
        super().__init__(model)
        self.agent_id = agent_id
        self.classroom_id = classroom_id
        self.health = HealthState.SUSCEPTIBLE
        self.infected_at = None
        self.exposed_at = None
        self.pos = pos
        self.vaccinated = vaccinated
        self.movement_probability = 0.3

    def is_susceptible(self):
        return self.health == HealthState.SUSCEPTIBLE

    def is_exposed(self):
        return self.health == HealthState.EXPOSED

    def is_infectious(self):
        return self.health == HealthState.INFECTIOUS

    def is_recovered(self):
        return self.health == HealthState.RECOVERED

    def expose(self):
        """Transition from Susceptible to Exposed"""
        if self.health == HealthState.SUSCEPTIBLE:
            self.health = HealthState.EXPOSED
            self.exposed_at = self.model.current_step

    def infect(self):
        """Transition from Exposed to Infectious"""
        if self.health == HealthState.EXPOSED:
            self.health = HealthState.INFECTIOUS
            self.infected_at = self.model.current_step

    def recover(self):
        """Transition from Infectious to Recovered"""
        if self.health == HealthState.INFECTIOUS:
            self.health = HealthState.RECOVERED

    def move(self):
        """
        Move to adjacent cell within classroom boundaries.
        """
        if self.pos is None:
            return

        if self.random.random() < self.movement_probability:
            x_min, x_max = self.model.get_classroom_bounds(self.classroom_id)
            possible_moves = self.model.grid.get_neighborhood(
                self.pos, moore=True, include_center=False
            )
            classroom_moves = [
                pos for pos in possible_moves if x_min <= pos[0] <= x_max
            ]
            if classroom_moves:
                # Distancing intervention is modelled as an active intervention with a reduction_factor
                distancing_active = any(
                    hasattr(i, 'reduction_factor') and i.is_active(self.model.current_step)
                    for i in self.model.interventions
                )
                
                if distancing_active:
                    # Prefer cells with fewer agents
                    less_crowded = [
                        pos for pos in classroom_moves
                        if len(self.model.grid.get_cell_list_contents([pos])) < 1
                    ]
                    classroom_moves = less_crowded if less_crowded else classroom_moves
                
                new_pos = self.random.choice(classroom_moves)
                self.model.grid.move_agent(self, new_pos)

    def step(self):
        """
        Execute one timestep (1 day) for an agent.
        
        SEIR transitions (discrete approximation):
        - E -> I: After incubation_time days (sigma = 1/incubation_time)
        - I -> R: After recovery_time days (gamma = 1/recovery_time)
        - S -> E: Via contact with infectious agents (probability beta per contact)
        """
        self.move()
        # Exposed -> Infectious after incubation period
        if self.is_exposed():
            time_exposed = self.model.current_step - self.exposed_at
            if time_exposed >= self.model.incubation_time:
                self.infect()

        # Infectious -> Recovered after recovery period
        if self.is_infectious():
            time_infected = self.model.current_step - self.infected_at
            if time_infected >= self.model.recovery_time:
                self.recover()
                return
            
        # Susceptible -> Exposed via within-class spatial contacts
        if self.is_susceptible():
            radius = self.model.infection_radius_cells
            neighbors = self.model.grid.get_neighbors(
                self.pos, moore=True, include_center=False, radius=radius
            )
            # Only consider infectious agents from same classroom
            infectious_agents = [
                a for a in neighbors
                if isinstance(a, PersonAgent) and a.is_infectious() and a.classroom_id == self.classroom_id
            ]

            if infectious_agents:
                effective_beta = self.model.get_effective_beta()
                # Vaccine reduces susceptibility
                if self.vaccinated:
                    effective_beta *= (1 - self.model.vaccine_efficacy)
                
                # Distance-weighted infection probability
                # Closer agents = higher transmission risk
                prob_stay_susceptible = 1.0
                
                for inf_agent in infectious_agents:
                    # Calculate Chebyshev distance (max of dx, dy)
                    dx = abs(self.pos[0] - inf_agent.pos[0])
                    dy = abs(self.pos[1] - inf_agent.pos[1])
                    distance = max(dx, dy)
                    
                    # Distance multiplier: closer = higher risk
                    if distance <= 1:
                        dist_mult = 1.0      
                    elif distance == 2:
                        dist_mult = 0.5
                    elif distance == 3:
                        dist_mult = 0.2        
                    else:
                        continue             
                    
                    # Apply distance-weighted transmission
                    beta_ij = effective_beta * dist_mult
                    # Combine independent infection risks from each infectious neighbor
                    prob_stay_susceptible *= (1 - beta_ij)
                
                # Calculate infection probability
                prob_get_exposed = 1 - prob_stay_susceptible

                if self.random.random() < prob_get_exposed:
                    self.expose()