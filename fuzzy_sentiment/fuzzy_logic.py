"""
A small fuzzy logic engine (Mamdani style), written from scratch.

How fuzzy logic works here, in four steps:

1. FUZZIFY   Turn each number into "how much it belongs to each word".
             Example: polarity 0.6 is 40% "positive" and 25% "very positive".

2. INFER     Check every rule. A rule like
                 IF polarity IS positive AND sarcasm IS low THEN sentiment IS positive
             fires with the strength of its weakest condition (AND = minimum).

3. AGGREGATE Each output word gets the strength of the strongest rule that
             points to it (combining rules = maximum).

4. DEFUZZIFY Turn the result back into one number by taking the "centre of mass"
             (centroid) of the output shapes.

The sentiment-specific variables and rules are in rules.py.
"""


# ---------------------------------------------------------------------------
# Membership functions: the "shapes" that describe a word like "positive"
# ---------------------------------------------------------------------------

class Trapezoid:
    """
    A trapezoid shape:

        1 |      ________
          |     /        \\
        0 |____/          \\____
             left  top    top  right
                  start   end

    The value is 0 before `left`, rises to 1 at `top_start`, stays 1 until
    `top_end`, then falls back to 0 at `right`.
    """

    def __init__(self, left, top_start, top_end, right):
        if not (left <= top_start <= top_end <= right):
            raise ValueError("Trapezoid points must be in order: left <= top_start <= top_end <= right")
        self.left = left
        self.top_start = top_start
        self.top_end = top_end
        self.right = right

    def membership(self, x):
        """How much does x belong to this shape? Returns a number from 0 to 1."""
        if x < self.left or x > self.right:
            return 0.0
        if self.top_start <= x <= self.top_end:
            return 1.0
        if x < self.top_start:
            # on the rising slope
            return (x - self.left) / (self.top_start - self.left)
        # on the falling slope
        return (self.right - x) / (self.right - self.top_end)

    def __repr__(self):
        return "Trapezoid(%g, %g, %g, %g)" % (self.left, self.top_start, self.top_end, self.right)


class Triangle(Trapezoid):
    """A triangle is just a trapezoid whose flat top is a single point."""

    def __init__(self, left, peak, right):
        Trapezoid.__init__(self, left, peak, peak, right)

    def __repr__(self):
        return "Triangle(%g, %g, %g)" % (self.left, self.top_start, self.right)


# ---------------------------------------------------------------------------
# Fuzzy variables and rules
# ---------------------------------------------------------------------------

class FuzzyVariable:
    """
    A variable such as "polarity", with a range of possible values and a set
    of named shapes ("terms") such as "negative", "neutral", "positive".
    """

    def __init__(self, name, minimum, maximum, terms):
        self.name = name
        self.minimum = minimum
        self.maximum = maximum
        self.terms = terms  # dictionary: term name -> shape

    def clamp(self, x):
        """Keep x inside the variable's range."""
        if x < self.minimum:
            return self.minimum
        if x > self.maximum:
            return self.maximum
        return x

    def fuzzify(self, x):
        """Return a dictionary: term name -> membership of x in that term."""
        x = self.clamp(x)
        result = {}
        for term_name, shape in self.terms.items():
            result[term_name] = shape.membership(x)
        return result

    def best_term(self, x):
        """The term that x belongs to the most."""
        memberships = self.fuzzify(x)
        best_name = None
        best_value = -1.0
        for term_name, value in memberships.items():
            if value > best_value:
                best_name = term_name
                best_value = value
        return best_name


class FuzzyRule:
    """
    One IF-THEN rule.

    `conditions` is a dictionary: variable name -> list of allowed terms.
    All variables must match (AND); inside one list any term may match (OR).

    Example:
        FuzzyRule(
            conditions={"polarity": ["positive", "very_positive"], "sarcasm": ["high"]},
            output="sentiment", output_term="negative",
            description="sarcastic praise",
        )
    means: IF polarity IS (positive OR very_positive) AND sarcasm IS high
           THEN sentiment IS negative
    """

    def __init__(self, conditions, output, output_term, description, weight=1.0):
        self.conditions = conditions
        self.output = output
        self.output_term = output_term
        self.description = description
        self.weight = weight  # between 0 and 1: how much we trust this rule

    def __str__(self):
        parts = []
        for variable, terms in self.conditions.items():
            if len(terms) == 1:
                parts.append(variable + " IS " + terms[0])
            else:
                parts.append(variable + " IS (" + " OR ".join(terms) + ")")
        text = "IF " + " AND ".join(parts) + " THEN " + self.output + " IS " + self.output_term
        if self.weight != 1.0:
            text += "  [weight %g]" % self.weight
        return text


class FuzzyKnowledgeBase:
    """Holds the input variables, the output variables and the rules."""

    def __init__(self, inputs, outputs, rules):
        self.inputs = {}
        for variable in inputs:
            self.inputs[variable.name] = variable

        self.outputs = {}
        for variable in outputs:
            self.outputs[variable.name] = variable

        self.rules = rules
        self.check_rules()

    def check_rules(self):
        """Catch typos early: every rule must use variables and terms that exist."""
        for rule in self.rules:
            for variable_name, terms in rule.conditions.items():
                if variable_name not in self.inputs:
                    raise ValueError("Rule uses unknown input '%s': %s" % (variable_name, rule))
                for term in terms:
                    if term not in self.inputs[variable_name].terms:
                        raise ValueError("Rule uses unknown term '%s': %s" % (term, rule))
            if rule.output not in self.outputs:
                raise ValueError("Rule uses unknown output '%s': %s" % (rule.output, rule))
            if rule.output_term not in self.outputs[rule.output].terms:
                raise ValueError("Rule uses unknown output term '%s': %s" % (rule.output_term, rule))


# ---------------------------------------------------------------------------
# The four steps
# ---------------------------------------------------------------------------

class Fuzzifier:
    """Step 1: turn plain numbers into memberships."""

    def __init__(self, knowledge_base):
        self.knowledge_base = knowledge_base

    def fuzzify(self, numbers):
        """
        `numbers` is a dictionary like {"polarity": 0.6, "sarcasm": 0.1, ...}.
        Returns {"polarity": {"positive": 0.4, ...}, "sarcasm": {...}, ...}.
        """
        memberships = {}
        for name, variable in self.knowledge_base.inputs.items():
            if name not in numbers:
                raise KeyError("Missing input value for '%s'" % name)
            memberships[name] = variable.fuzzify(numbers[name])
        return memberships


class InferenceEngine:
    """Steps 2 and 3: fire the rules and combine their results."""

    def __init__(self, knowledge_base):
        self.knowledge_base = knowledge_base

    def rule_strength(self, rule, memberships):
        """How strongly a rule fires: the weakest of its conditions (AND = min)."""
        strength = 1.0
        for variable_name, allowed_terms in rule.conditions.items():
            # OR between the allowed terms = take the largest membership
            best = 0.0
            for term in allowed_terms:
                best = max(best, memberships[variable_name][term])
            # AND between conditions = take the smallest
            strength = min(strength, best)
        return strength * rule.weight

    def fire_rules(self, memberships):
        """Return a list of (rule, strength) pairs, one per rule."""
        results = []
        for rule in self.knowledge_base.rules:
            results.append((rule, self.rule_strength(rule, memberships)))
        return results

    def combine(self, fired_rules):
        """
        For every output term, keep the strength of the strongest rule that
        points to it. Returns {"sentiment": {"positive": 0.7, ...}, ...}.
        """
        combined = {}
        for output_name, variable in self.knowledge_base.outputs.items():
            combined[output_name] = {}
            for term in variable.terms:
                combined[output_name][term] = 0.0

        for rule, strength in fired_rules:
            current = combined[rule.output][rule.output_term]
            combined[rule.output][rule.output_term] = max(current, strength)
        return combined


class Defuzzifier:
    """Step 4: turn the combined fuzzy output back into one number (centroid method)."""

    def __init__(self, steps=401):
        self.steps = steps  # how finely we sample the output range

    def defuzzify(self, variable, term_strengths):
        """
        Each output shape is "cut off" at the strength of its rules, the cut
        shapes are laid on top of each other, and we return the x position of
        the centre of mass of that combined area.

        Returns None if no rule fired at all.
        """
        step_size = (variable.maximum - variable.minimum) / (self.steps - 1)

        weighted_sum = 0.0
        total_area = 0.0
        for i in range(self.steps):
            x = variable.minimum + i * step_size

            # height of the combined shape at x
            height = 0.0
            for term_name, strength in term_strengths.items():
                if strength > 0:
                    cut_shape = min(strength, variable.terms[term_name].membership(x))
                    height = max(height, cut_shape)

            weighted_sum += x * height
            total_area += height

        if total_area == 0:
            return None
        return weighted_sum / total_area


def run_fuzzy_system(knowledge_base, numbers):
    """
    Run all four steps. Returns a dictionary with everything that happened,
    so the analyzer can explain its decision.
    """
    memberships = Fuzzifier(knowledge_base).fuzzify(numbers)

    engine = InferenceEngine(knowledge_base)
    fired_rules = engine.fire_rules(memberships)
    combined = engine.combine(fired_rules)

    defuzzifier = Defuzzifier()
    outputs = {}
    for output_name, variable in knowledge_base.outputs.items():
        outputs[output_name] = defuzzifier.defuzzify(variable, combined[output_name])

    # Sort rules strongest first, and drop those that did not fire.
    active_rules = []
    for rule, strength in fired_rules:
        if strength > 0:
            active_rules.append((rule, strength))
    active_rules.sort(key=strength_of, reverse=True)

    return {
        "memberships": memberships,
        "active_rules": active_rules,
        "combined": combined,
        "outputs": outputs,
    }


def strength_of(rule_and_strength):
    """Helper for sorting (rule, strength) pairs by strength."""
    return rule_and_strength[1]
