class Intervention:
    """Base class for interventions that modify transmission during active period."""
    def __init__(self, name, start_day, end_day):
        self.name = name
        self.start_day = start_day
        self.end_day = end_day

    def is_active(self, current_day):
        return self.start_day <= current_day <= self.end_day

    def modify_beta(self, beta, model):
        raise NotImplementedError


class MaskUse(Intervention):
    """Mask intervention - reduces beta by protection_factor when active."""
    def __init__(self, start_day, end_day, protection_factor=0.7):
        super().__init__("MaskUse", start_day, end_day)
        self.protection_factor = protection_factor

    def modify_beta(self, beta, model):
        if self.is_active(model.current_step):
            return beta * (1 - self.protection_factor)
        return beta


class Distancing(Intervention):
    """Distancing intervention - reduces transmission through contact reduction."""
    def __init__(self, start_day, end_day, reduction_factor=0.5):
        super().__init__("Distancing", start_day, end_day)
        self.reduction_factor = reduction_factor

    def modify_beta(self, beta, model):
        if self.is_active(model.current_step):
            return beta * (1 - self.reduction_factor)
        return beta


class Vaccination(Intervention):
    """Dynamic vaccination - vaccinates susceptible students during campaign."""
    def __init__(self, start_day, end_day, daily_coverage=0.25, efficacy=0.7):
        super().__init__("Vaccination", start_day, end_day)
        self.daily_coverage = daily_coverage
        self.efficacy = efficacy

    def apply_daily(self, model):
        """Vaccinate susceptible students """
        if not self.is_active(model.current_step):
            return
        
        susceptible = [a for a in model.agents 
                      if hasattr(a, 'is_susceptible') and a.is_susceptible() 
                      and not a.vaccinated]
        
        if susceptible:
            num_to_vaccinate = max(1, int(len(susceptible) * self.daily_coverage))
            if num_to_vaccinate > 0:
                to_vaccinate = model.random.sample(susceptible, num_to_vaccinate)
                for agent in to_vaccinate:
                    agent.vaccinated = True

    def modify_beta(self, beta, model):
        return beta  