"""Topic-based AI Quiz Generator with curated curriculum bank, algorithmic problem synthesis, and optional LLM mode."""

from __future__ import annotations

import json
import random
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from config import GEMINI_API_KEY, OPENAI_API_KEY

# Curated high-accuracy school-level MCQ bank across all 5 subjects and 25 topics.
# Each tuple: (question_text, [4 options], correct_option_index, explanation)
CURATED_QUESTION_BANK: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
    "Physics": {
        "Laws of Motion": [
            {
                "question": "According to Newton's First Law of Motion, an object continues in its state of rest or uniform motion unless acted upon by:",
                "options": [
                    "An unbalanced external force",
                    "Internal friction only",
                    "Constant velocity",
                    "Zero momentum",
                ],
                "answer": "An unbalanced external force",
                "explanation": "Inertia resists changes in motion; only a net (unbalanced) external force produces acceleration.",
            },
            {
                "question": "What is the SI unit of linear momentum?",
                "options": ["kg·m/s", "kg·m/s²", "N·s²", "Joule"],
                "answer": "kg·m/s",
                "explanation": "Momentum p = m × v, so its SI unit is kilogram × meter/second (kg·m/s), equivalent to N·s.",
            },
            {
                "question": "If the net force acting on a body of constant mass is doubled, its acceleration:",
                "options": ["Doubles", "Halves", "Remains the same", "Becomes four times"],
                "answer": "Doubles",
                "explanation": "By Newton's Second Law (F = m·a), acceleration is directly proportional to net force for constant mass.",
            },
            {
                "question": "Action and reaction forces described by Newton's Third Law:",
                "options": [
                    "Act on two different bodies",
                    "Act on the same body",
                    "Always cancel each other out on one object",
                    "Have different magnitudes",
                ],
                "answer": "Act on two different bodies",
                "explanation": "Action and reaction are equal and opposite, but act on different interacting objects so they do not cancel on a single body.",
            },
        ],
        "Work, Energy & Power": [
            {
                "question": "When is the mechanical work done by a constant force equal to zero?",
                "options": [
                    "When displacement is perpendicular to the force",
                    "When the force is in the same direction as motion",
                    "When speed increases",
                    "When power is positive",
                ],
                "answer": "When displacement is perpendicular to the force",
                "explanation": "Work W = F · d · cos(θ). Since cos(90°) = 0, a perpendicular force does zero work.",
            },
            {
                "question": "If the velocity of a moving car doubles, its kinetic energy becomes:",
                "options": ["Four times", "Two times", "Half", "Eight times"],
                "answer": "Four times",
                "explanation": "Kinetic energy KE = ½mv². Doubling v increases v² by a factor of 2² = 4.",
            },
            {
                "question": "One kilowatt-hour (1 kWh) is a commercial unit of:",
                "options": ["Energy", "Power", "Force", "Momentum"],
                "answer": "Energy",
                "explanation": "Power × time = Energy. 1 kWh = 1000 W × 3600 s = 3.6 × 10⁶ Joules.",
            },
            {
                "question": "The rate of doing work is defined as:",
                "options": ["Power", "Impulse", "Torque", "Potential Energy"],
                "answer": "Power",
                "explanation": "Power P = Work / Time, measured in Watts (1 W = 1 J/s).",
            },
        ],
        "Optics & Light": [
            {
                "question": "Which mirror is commonly used as a rear-view mirror in vehicles because it gives a wider field of view?",
                "options": ["Convex mirror", "Concave mirror", "Plane mirror", "Parabolic mirror"],
                "answer": "Convex mirror",
                "explanation": "A convex mirror always forms an erect, diminished virtual image and provides a wide field of view.",
            },
            {
                "question": "Snell's Law of Refraction relates the angle of incidence (i) and angle of refraction (r) as:",
                "options": [
                    "sin(i) / sin(r) = constant",
                    "cos(i) / cos(r) = constant",
                    "i + r = 90°",
                    "tan(i) × tan(r) = 1",
                ],
                "answer": "sin(i) / sin(r) = constant",
                "explanation": "Snell's Law states n₁ sin(i) = n₂ sin(r), so sin(i)/sin(r) = n₂/n₁ is constant for two media.",
            },
            {
                "question": "What is the focal length of a lens whose optical power is +2.0 Diopters?",
                "options": ["+0.50 m", "+2.0 m", "-0.50 m", "+5.0 m"],
                "answer": "+0.50 m",
                "explanation": "Power P = 1 / f (in meters). Therefore f = 1 / 2.0 = +0.50 m.",
            },
            {
                "question": "Splitting of white light into its constituent spectrum colors through a glass prism is called:",
                "options": ["Dispersion", "Diffraction", "Polarization", "Total internal reflection"],
                "answer": "Dispersion",
                "explanation": "Different wavelengths refract by slightly different angles in glass, causing dispersion.",
            },
        ],
        "Electricity & Circuits": [
            {
                "question": "When resistors are connected in parallel across a battery, which quantity remains the same across every resistor?",
                "options": ["Voltage (Potential Difference)", "Current", "Power", "Resistance"],
                "answer": "Voltage (Potential Difference)",
                "explanation": "In a parallel circuit, all branches share the same two nodes, so voltage is identical across each branch.",
            },
            {
                "question": "What is the equivalent resistance of two 6 Ω resistors connected in series?",
                "options": ["12 Ω", "3 Ω", "6 Ω", "36 Ω"],
                "answer": "12 Ω",
                "explanation": "Series resistances add directly: R_eq = R₁ + R₂ = 6 + 6 = 12 Ω.",
            },
            {
                "question": "What is the equivalent resistance of two 6 Ω resistors connected in parallel?",
                "options": ["3 Ω", "12 Ω", "1.5 Ω", "6 Ω"],
                "answer": "3 Ω",
                "explanation": "1/R_eq = 1/6 + 1/6 = 2/6, so R_eq = 3 Ω.",
            },
            {
                "question": "Electrical power dissipated in a resistor R carrying current I is given by:",
                "options": ["I²R", "IR", "I/R", "V/I²"],
                "answer": "I²R",
                "explanation": "From P = VI and V = IR, substituting V yields P = I²R.",
            },
        ],
        "Thermodynamics": [
            {
                "question": "The First Law of Thermodynamics is fundamentally a statement of conservation of:",
                "options": ["Energy", "Entropy", "Mass", "Momentum"],
                "answer": "Energy",
                "explanation": "ΔU = Q - W states that heat added equals change in internal energy plus work done.",
            },
            {
                "question": "In an isothermal process for an ideal gas, which quantity stays constant?",
                "options": ["Temperature", "Pressure", "Volume", "Heat transfer"],
                "answer": "Temperature",
                "explanation": "'Iso-thermal' literally means constant temperature (ΔT = 0).",
            },
            {
                "question": "Heat transfer that does not require any material medium is:",
                "options": ["Radiation", "Conduction", "Convection", "Advection"],
                "answer": "Radiation",
                "explanation": "Thermal radiation travels as electromagnetic waves and can propagate through vacuum.",
            },
            {
                "question": "Absolute zero on the Kelvin scale (0 K) corresponds to:",
                "options": ["-273.15 °C", "0 °C", "-100 °C", "-373.15 °C"],
                "answer": "-273.15 °C",
                "explanation": "T(K) = T(°C) + 273.15, so 0 K = -273.15 °C.",
            },
        ],
    },
    "Chemistry": {
        "Atomic Structure": [
            {
                "question": "Isotopes of the same element always have the same number of:",
                "options": ["Protons", "Neutrons", "Mass number", "Nucleons"],
                "answer": "Protons",
                "explanation": "Isotopes share the same atomic number (protons) but differ in neutron count.",
            },
            {
                "question": "What is the maximum number of electrons that can occupy the L-shell (n = 2)?",
                "options": ["8", "2", "18", "32"],
                "answer": "8",
                "explanation": "Maximum electrons in shell n is 2n². For n = 2, 2(2²) = 8.",
            },
            {
                "question": "Who discovered the positively charged nucleus via the gold-foil alpha scattering experiment?",
                "options": ["Ernest Rutherford", "J.J. Thomson", "Niels Bohr", "John Dalton"],
                "answer": "Ernest Rutherford",
                "explanation": "Rutherford observed rare large-angle deflections, proving mass and positive charge sit in a tiny nucleus.",
            },
            {
                "question": "Which subatomic particle carries a negligible mass and a -1 elementary charge?",
                "options": ["Electron", "Proton", "Neutron", "Alpha particle"],
                "answer": "Electron",
                "explanation": "Electrons have a -1 charge and roughly 1/1836 the mass of a proton.",
            },
        ],
        "Chemical Bonding": [
            {
                "question": "An ionic bond is typically formed by:",
                "options": [
                    "Complete transfer of electrons from a metal to a non-metal",
                    "Equal sharing of electrons between two non-metals",
                    "Delocalized electrons in a metal lattice",
                    "Weak dipole-dipole attraction",
                ],
                "answer": "Complete transfer of electrons from a metal to a non-metal",
                "explanation": "Metals lose electrons to form cations and non-metals gain them to form anions, attracting electrostatically.",
            },
            {
                "question": "How many covalent bonds are present in a single nitrogen molecule (N₂)?",
                "options": ["Triple bond (3)", "Single bond (1)", "Double bond (2)", "Ionic bond"],
                "answer": "Triple bond (3)",
                "explanation": "Each N atom has 5 valence electrons and shares 3 pairs to complete an octet (N≡N).",
            },
            {
                "question": "Which intermolecular force explains the unusually high boiling point of water (H₂O)?",
                "options": ["Hydrogen bonding", "London dispersion only", "Ionic attraction", "Metallic bonding"],
                "answer": "Hydrogen bonding",
                "explanation": "Strong hydrogen bonds between δ+ H and δ- O atoms require extra thermal energy to break.",
            },
            {
                "question": "According to VSEPR theory, the molecular geometry of methane (CH₄) is:",
                "options": ["Tetrahedral", "Trigonal planar", "Linear", "Bent"],
                "answer": "Tetrahedral",
                "explanation": "Four bonding electron pairs around carbon repel equally into a tetrahedral shape (109.5°).",
            },
        ],
        "Acids, Bases & Salts": [
            {
                "question": "What is the pH of a neutral aqueous solution at 25 °C?",
                "options": ["7", "0", "14", "1"],
                "answer": "7",
                "explanation": "At 25 °C, pure water has [H⁺] = 10⁻⁷ M, giving pH = -log₁₀(10⁻⁷) = 7.",
            },
            {
                "question": "When an acid reacts with a metal carbonate, which gas is briskly evolved?",
                "options": ["Carbon dioxide (CO₂)", "Hydrogen (H₂)", "Oxygen (O₂)", "Chlorine (Cl₂)"],
                "answer": "Carbon dioxide (CO₂)",
                "explanation": "Acid + Metal Carbonate → Salt + Water + Carbon Dioxide gas.",
            },
            {
                "question": "A solution turns red litmus paper blue. Its pH is most likely:",
                "options": ["10", "3", "5", "7"],
                "answer": "10",
                "explanation": "Bases turn red litmus blue and have pH values greater than 7.",
            },
            {
                "question": "What is the chemical formula of Baking Soda?",
                "options": ["NaHCO₃", "Na₂CO₃·10H₂O", "CaOCl₂", "NaOH"],
                "answer": "NaHCO₃",
                "explanation": "Baking soda is sodium hydrogen carbonate (sodium bicarbonate), NaHCO₃.",
            },
        ],
        "Organic Chemistry Basics": [
            {
                "question": "Which functional group characterizes alcohols?",
                "options": ["-OH (Hydroxyl)", "-COOH (Carboxyl)", "-CHO (Aldehyde)", "-NH₂ (Amino)"],
                "answer": "-OH (Hydroxyl)",
                "explanation": "Alcohols contain a hydroxyl (-OH) group bonded to a saturated carbon atom.",
            },
            {
                "question": "What is the general molecular formula for alkanes (saturated hydrocarbons)?",
                "options": ["CₙH₂ₙ₊₂", "CₙH₂ₙ", "CₙH₂ₙ₋₂", "CₙHₙ"],
                "answer": "CₙH₂ₙ₊₂",
                "explanation": "Alkanes have only single C-C bonds and follow CₙH₂ₙ₊₂ (e.g., CH₄, C₂H₆).",
            },
            {
                "question": "Compounds having the same molecular formula but different structural arrangements are called:",
                "options": ["Structural isomers", "Isotopes", "Allotropes", "Polymers"],
                "answer": "Structural isomers",
                "explanation": "Isomers share the same molecular formula yet differ in connectivity or spatial arrangement.",
            },
            {
                "question": "What is the IUPAC name for CH₃–CH₂–COOH?",
                "options": ["Propanoic acid", "Ethanoic acid", "Butanoic acid", "Propanal"],
                "answer": "Propanoic acid",
                "explanation": "The chain has 3 carbon atoms including the -COOH carbon, hence propanoic acid.",
            },
        ],
        "Periodic Classification": [
            {
                "question": "In the Modern Periodic Table, elements are arranged in order of increasing:",
                "options": ["Atomic number", "Atomic mass", "Neutron count", "Density"],
                "answer": "Atomic number",
                "explanation": "Henry Moseley showed atomic number (proton count) governs periodic chemical properties.",
            },
            {
                "question": "As you move from left to right across a period, atomic radius generally:",
                "options": ["Decreases", "Increases", "Stays identical", "Doubles"],
                "answer": "Decreases",
                "explanation": "Increasing nuclear charge pulls electrons closer within the same principal shell.",
            },
            {
                "question": "Group 18 elements (He, Ne, Ar) are chemically inert mainly because they have:",
                "options": [
                    "Completely filled valence electron shells",
                    "High metallic luster",
                    "Half-filled d-orbitals",
                    "Very low ionization energy",
                ],
                "answer": "Completely filled valence electron shells",
                "explanation": "Stable duplet (He) or octet configurations leave little tendency to gain or lose electrons.",
            },
            {
                "question": "Which group contains the most reactive non-metals (halogens)?",
                "options": ["Group 17", "Group 1", "Group 2", "Group 14"],
                "answer": "Group 17",
                "explanation": "Halogens (F, Cl, Br, I) need only 1 electron to complete their octet, making them highly reactive.",
            },
        ],
    },
    "Biology": {
        "Cell Structure & Function": [
            {
                "question": "Which organelle is known as the powerhouse of the eukaryotic cell because it generates ATP?",
                "options": ["Mitochondrion", "Golgi apparatus", "Lysosome", "Ribosome"],
                "answer": "Mitochondrion",
                "explanation": "Mitochondria perform aerobic cellular respiration to synthesize ATP.",
            },
            {
                "question": "Which structure is present in plant cells but absent in animal cells?",
                "options": ["Cellulose cell wall", "Plasma membrane", "Nucleus", "Endoplasmic reticulum"],
                "answer": "Cellulose cell wall",
                "explanation": "Plant cells have a rigid cellulose cell wall (and chloroplasts) outside the cell membrane.",
            },
            {
                "question": "Protein synthesis takes place directly on which cellular structure?",
                "options": ["Ribosomes", "Vacuoles", "Peroxisomes", "Centrioles"],
                "answer": "Ribosomes",
                "explanation": "Ribosomes translate mRNA codons into polypeptide chains.",
            },
            {
                "question": "Osmosis specifically refers to the movement of:",
                "options": [
                    "Water molecules across a selectively permeable membrane",
                    "Glucose molecules via active transport",
                    "Sodium ions against a gradient",
                    "Proteins through exocytosis",
                ],
                "answer": "Water molecules across a selectively permeable membrane",
                "explanation": "Osmosis is passive diffusion of solvent (water) from higher water potential to lower water potential.",
            },
        ],
        "Human Physiology": [
            {
                "question": "Which chamber of the human heart pumps oxygenated blood into the aorta for systemic circulation?",
                "options": ["Left ventricle", "Right ventricle", "Right atrium", "Left atrium"],
                "answer": "Left ventricle",
                "explanation": "The thick-walled left ventricle pumps oxygen-rich blood through the aorta to the whole body.",
            },
            {
                "question": "Where does most chemical digestion and nutrient absorption occur in the human digestive tract?",
                "options": ["Small intestine", "Stomach", "Esophagus", "Large intestine"],
                "answer": "Small intestine",
                "explanation": "Villi and microvilli in the small intestine maximize surface area for absorbing digested nutrients.",
            },
            {
                "question": "The functional filtration unit of the human kidney is the:",
                "options": ["Nephron", "Neuron", "Alveolus", "Hepatocyte"],
                "answer": "Nephron",
                "explanation": "Each kidney contains roughly a million nephrons that filter blood plasma and form urine.",
            },
            {
                "question": "Which blood component is primarily responsible for transporting oxygen using hemoglobin?",
                "options": ["Red blood cells (Erythrocytes)", "Platelets", "Plasma proteins", "Neutrophils"],
                "answer": "Red blood cells (Erythrocytes)",
                "explanation": "Hemoglobin inside red blood cells binds oxygen reversibly in the lungs and releases it in tissues.",
            },
        ],
        "Genetics & Heredity": [
            {
                "question": "In a monohybrid cross between two heterozygous tall pea plants (Tt × Tt), what is the phenotypic ratio?",
                "options": ["3 Tall : 1 Short", "1 Tall : 1 Short", "1 Tall : 2 : 1", "All Tall"],
                "answer": "3 Tall : 1 Short",
                "explanation": "Genotypes TT, Tt, Tt express tall (3), while tt expresses short (1).",
            },
            {
                "question": "In DNA, adenine (A) always pairs via hydrogen bonds with:",
                "options": ["Thymine (T)", "Cytosine (C)", "Guanine (G)", "Uracil (U)"],
                "answer": "Thymine (T)",
                "explanation": "Chargaff's base-pairing rule in DNA pairs A with T and G with C (U replaces T in RNA).",
            },
            {
                "question": "How many chromosomes are normally found in a human somatic (body) cell?",
                "options": ["46 (23 pairs)", "23", "44", "48"],
                "answer": "46 (23 pairs)",
                "explanation": "Human somatic cells are diploid (2n = 46), whereas gametes are haploid (n = 23).",
            },
            {
                "question": "Which type of cell division produces four genetically distinct haploid gametes?",
                "options": ["Meiosis", "Mitosis", "Binary fission", "Budding"],
                "answer": "Meiosis",
                "explanation": "Meiosis halves the chromosome number and introduces variation through crossing-over.",
            },
        ],
        "Plant Photosynthesis": [
            {
                "question": "In which part of the chloroplast do the light-dependent reactions of photosynthesis occur?",
                "options": ["Thylakoid membranes", "Stroma", "Outer envelope", "Mitochondrial matrix"],
                "answer": "Thylakoid membranes",
                "explanation": "Chlorophyll embedded in thylakoid membranes captures light energy to produce ATP and NADPH.",
            },
            {
                "question": "What is the primary source of the oxygen gas (O₂) released during photosynthesis?",
                "options": ["Splitting of water (H₂O)", "Carbon dioxide (CO₂)", "Glucose breakdown", "Chlorophyll decay"],
                "answer": "Splitting of water (H₂O)",
                "explanation": "Photolysis of water molecules releases O₂ as a byproduct.",
            },
            {
                "question": "The Calvin cycle (light-independent stage) uses ATP and NADPH to fix CO₂ into sugars in the:",
                "options": ["Stroma", "Thylakoid lumen", "Cytoplasm", "Guard cells only"],
                "answer": "Stroma",
                "explanation": "Enzymes such as RuBisCO catalyze carbon fixation inside the chloroplast stroma.",
            },
            {
                "question": "Tiny pores on leaf surfaces that regulate gas exchange and transpiration are called:",
                "options": ["Stomata", "Lenticels", "Xylem vessels", "Trichomes"],
                "answer": "Stomata",
                "explanation": "Guard cells open and close stomata to balance CO₂ uptake with water vapor loss.",
            },
        ],
        "Ecology & Environment": [
            {
                "question": "Roughly what percentage of energy is transferred from one trophic level to the next in an ecological pyramid?",
                "options": ["10%", "50%", "90%", "1%"],
                "answer": "10%",
                "explanation": "Lindeman's 10% law states about 90% of energy is lost as metabolic heat or used by the organism.",
            },
            {
                "question": "Organisms that convert dead organic matter back into inorganic nutrients are called:",
                "options": ["Decomposers", "Primary producers", "Apex predators", "Herbivores"],
                "answer": "Decomposers",
                "explanation": "Fungi and bacteria recycle nutrients back into soil for producers.",
            },
            {
                "question": "Which gas contributes most significantly to human-driven enhanced greenhouse warming?",
                "options": ["Carbon dioxide (CO₂)", "Nitrogen (N₂)", "Argon (Ar)", "Oxygen (O₂)"],
                "answer": "Carbon dioxide (CO₂)",
                "explanation": "Fossil fuel combustion increases atmospheric CO₂, trapping outgoing infrared radiation.",
            },
            {
                "question": "A symbiotic relationship in which both participating species benefit is called:",
                "options": ["Mutualism", "Parasitism", "Commensalism", "Competition"],
                "answer": "Mutualism",
                "explanation": "In mutualism (e.g., bees and flowering plants), both partners gain a fitness advantage.",
            },
        ],
    },
    "Mathematics": {
        "Quadratic Equations": [
            {
                "question": "For a quadratic equation ax² + bx + c = 0 (a ≠ 0), when are the roots real and equal?",
                "options": ["b² - 4ac = 0", "b² - 4ac > 0", "b² - 4ac < 0", "b = 0"],
                "answer": "b² - 4ac = 0",
                "explanation": "When the discriminant Δ = b² - 4ac equals zero, both roots equal -b/(2a).",
            },
            {
                "question": "What is the sum of the roots of 2x² - 7x + 3 = 0?",
                "options": ["7/2", "-7/2", "3/2", "2/7"],
                "answer": "7/2",
                "explanation": "By Vieta's formulas, sum of roots α + β = -b/a = -(-7)/2 = 7/2.",
            },
            {
                "question": "What is the product of the roots of x² - 5x + 6 = 0?",
                "options": ["6", "5", "-6", "-5"],
                "answer": "6",
                "explanation": "Product of roots α·β = c/a = 6/1 = 6 (roots are 2 and 3).",
            },
        ],
        "Trigonometry": [
            {
                "question": "What is the exact value of sin²(30°) + cos²(30°)?",
                "options": ["1", "0.5", "√3/2", "2"],
                "answer": "1",
                "explanation": "The Pythagorean trigonometric identity sin²(θ) + cos²(θ) = 1 holds for every angle θ.",
            },
            {
                "question": "If tan(θ) = 1 for an acute angle θ, what is the value of θ?",
                "options": ["45°", "30°", "60°", "90°"],
                "answer": "45°",
                "explanation": "Since sin(45°) = cos(45°) = √2/2, tan(45°) = 1.",
            },
            {
                "question": "In a right triangle, if sin(θ) = 3/5, what is cos(θ) for acute θ?",
                "options": ["4/5", "3/4", "5/4", "2/5"],
                "answer": "4/5",
                "explanation": "Using the 3-4-5 right triangle or cos(θ) = √(1 - 9/25) = 4/5.",
            },
            {
                "question": "What is the value of sec²(θ) - tan²(θ)?",
                "options": ["1", "0", "-1", "2"],
                "answer": "1",
                "explanation": "Dividing sin²θ + cos²θ = 1 by cos²θ gives tan²θ + 1 = sec²θ.",
            },
        ],
        "Probability & Statistics": [
            {
                "question": "Two fair coins are tossed simultaneously. What is the probability of getting at least one head?",
                "options": ["3/4", "1/2", "1/4", "2/3"],
                "answer": "3/4",
                "explanation": "Outcomes are {HH, HT, TH, TT}. Three out of four contain at least one head (3/4).",
            },
            {
                "question": "What is the median of the dataset [4, 9, 2, 11, 7]?",
                "options": ["7", "9", "6.6", "4"],
                "answer": "7",
                "explanation": "Sorting gives [2, 4, 7, 9, 11]; the middle value is 7.",
            },
            {
                "question": "If the probability of an event E occurring is 0.35, what is the probability of 'not E'?",
                "options": ["0.65", "0.35", "0.50", "1.35"],
                "answer": "0.65",
                "explanation": "P(not E) = 1 - P(E) = 1 - 0.35 = 0.65.",
            },
            {
                "question": "A card is drawn at random from a standard 52-card deck. What is the probability of drawing a King?",
                "options": ["1/13", "1/52", "1/4", "4/13"],
                "answer": "1/13",
                "explanation": "There are 4 Kings in 52 cards: 4/52 = 1/13.",
            },
        ],
        "Coordinate Geometry": [
            {
                "question": "What is the distance between the points (0, 0) and (3, 4)?",
                "options": ["5", "7", "√7", "25"],
                "answer": "5",
                "explanation": "Distance = √((3-0)² + (4-0)²) = √(9 + 16) = √25 = 5.",
            },
            {
                "question": "What is the midpoint of the segment joining (2, 6) and (8, 10)?",
                "options": ["(5, 8)", "(6, 4)", "(10, 16)", "(4, 8)"],
                "answer": "(5, 8)",
                "explanation": "Midpoint = ((2+8)/2, (6+10)/2) = (5, 8).",
            },
            {
                "question": "Two non-vertical lines are perpendicular if the product of their slopes m₁ · m₂ equals:",
                "options": ["-1", "1", "0", "2"],
                "answer": "-1",
                "explanation": "Perpendicular slopes are negative reciprocals: m₁ · m₂ = -1.",
            },
            {
                "question": "What is the slope of the line 2y = 6x - 8?",
                "options": ["3", "6", "-4", "2"],
                "answer": "3",
                "explanation": "Rewriting in slope-intercept form gives y = 3x - 4, so slope m = 3.",
            },
        ],
        "Differential Calculus": [
            {
                "question": "What is the derivative of f(x) = x³ + 5x with respect to x?",
                "options": ["3x² + 5", "3x² + 5x", "x² + 5", "3x³ + 5"],
                "answer": "3x² + 5",
                "explanation": "Applying the power rule d/dx(xⁿ) = n·xⁿ⁻¹ gives 3x² + 5.",
            },
            {
                "question": "What is the derivative of sin(x) with respect to x?",
                "options": ["cos(x)", "-cos(x)", "-sin(x)", "tan(x)"],
                "answer": "cos(x)",
                "explanation": "Standard trigonometric derivative: d/dx[sin(x)] = cos(x).",
            },
            {
                "question": "At a local maximum or minimum of a differentiable function f(x), the first derivative f'(x) is:",
                "options": ["0", "Undefined always", "Positive", "Equal to f(x)"],
                "answer": "0",
                "explanation": "Tangent lines are horizontal at smooth local extrema, so f'(x) = 0.",
            },
            {
                "question": "What is the derivative of e^(2x) with respect to x?",
                "options": ["2e^(2x)", "e^(2x)", "2xe^(2x)", "e^x"],
                "answer": "2e^(2x)",
                "explanation": "By the chain rule, d/dx[e^(2x)] = e^(2x) · d/dx(2x) = 2e^(2x).",
            },
        ],
    },
    "English": {
        "Reading Comprehension": [
            {
                "question": "When a passage states an idea indirectly through clues and context rather than directly, the reader must:",
                "options": ["Make an inference", "Skim only titles", "Memorize dates", "Ignore tone"],
                "answer": "Make an inference",
                "explanation": "Inferring combines textual evidence with logical reasoning to understand implied meaning.",
            },
            {
                "question": "The 'main idea' of an informational paragraph is best described as:",
                "options": [
                    "The central point that the supporting details explain",
                    "The very first proper noun mentioned",
                    "A minor statistical example",
                    "The longest sentence in the text",
                ],
                "answer": "The central point that the supporting details explain",
                "explanation": "Supporting details illustrate or justify the paragraph's overarching central claim.",
            },
            {
                "question": "An author's 'tone' in an essay refers to:",
                "options": [
                    "The author's attitude toward the subject or audience",
                    "The font size of the text",
                    "The chronological setting of the story",
                    "The number of paragraphs",
                ],
                "answer": "The author's attitude toward the subject or audience",
                "explanation": "Word choice (diction) and syntax reveal whether an author's attitude is objective, critical, hopeful, etc.",
            },
            {
                "question": "Which transition word signals a contrast between two ideas?",
                "options": ["However", "Furthermore", "Therefore", "Similarly"],
                "answer": "However",
                "explanation": "'However' introduces an opposing or contrasting statement, unlike additive or causal transitions.",
            },
        ],
        "Grammar & Syntax": [
            {
                "question": "Choose the grammatically correct sentence:",
                "options": [
                    "Neither the teacher nor the students were late.",
                    "Neither the teacher nor the students was late.",
                    "Neither the teacher or the students were late.",
                    "Neither the teacher nor the students is late.",
                ],
                "answer": "Neither the teacher nor the students were late.",
                "explanation": "With 'neither...nor', the verb agrees with the nearer subject ('students', plural -> 'were').",
            },
            {
                "question": "Identify the passive voice sentence:",
                "options": [
                    "The science project was presented by Maya.",
                    "Maya presented the science project.",
                    "Maya is preparing her science slides.",
                    "Maya will present tomorrow.",
                ],
                "answer": "The science project was presented by Maya.",
                "explanation": "In passive voice, the receiver of the action becomes the subject ('was presented by').",
            },
            {
                "question": "Select the correct pronoun: 'Between you and ____, the quiz was straightforward.'",
                "options": ["me", "I", "myself", "we"],
                "answer": "me",
                "explanation": "Prepositions like 'between' take object pronouns ('me', not subject pronoun 'I').",
            },
            {
                "question": "Which sentence uses a semicolon correctly?",
                "options": [
                    "She studied for two hours; consequently, she felt confident.",
                    "She studied for two hours; because she wanted an A.",
                    "Although she studied; she felt nervous.",
                    "She bought; notebooks, pens, and rulers.",
                ],
                "answer": "She studied for two hours; consequently, she felt confident.",
                "explanation": "A semicolon joins two independent clauses, often before a conjunctive adverb like 'consequently'.",
            },
        ],
        "Vocabulary & Usage": [
            {
                "question": "Which word is the closest synonym for 'concise'?",
                "options": ["Succinct", "Verbose", "Ambiguous", "Tedious"],
                "answer": "Succinct",
                "explanation": "'Concise' and 'succinct' both mean expressing much in few clear words.",
            },
            {
                "question": "What is the best antonym for 'ephemeral'?",
                "options": ["Permanent", "Brief", "Fragile", "Fleeting"],
                "answer": "Permanent",
                "explanation": "'Ephemeral' means short-lived, so its opposite is 'permanent' or 'enduring'.",
            },
            {
                "question": "Choose the correctly spelled word:",
                "options": ["Accommodate", "Acommodate", "Accomodate", "Acomodate"],
                "answer": "Accommodate",
                "explanation": "'Accommodate' has double 'c' and double 'm'.",
            },
            {
                "question": "In the sentence 'The speaker gave a lucid explanation', 'lucid' means:",
                "options": ["Clear and easy to understand", "Loud and aggressive", "Long and boring", "Secretive"],
                "answer": "Clear and easy to understand",
                "explanation": "'Lucid' denotes clarity of expression or thought.",
            },
        ],
        "Essay & Precis Writing": [
            {
                "question": "What is the primary purpose of a thesis statement in an argumentative essay?",
                "options": [
                    "To state the central claim and line of reasoning",
                    "To list every bibliographic citation",
                    "To summarize the conclusion word-for-word",
                    "To replace topic sentences in body paragraphs",
                ],
                "answer": "To state the central claim and line of reasoning",
                "explanation": "A clear thesis anchors the essay's main argument and previews its supporting points.",
            },
            {
                "question": "A well-written précis should typically be about what length relative to the original passage?",
                "options": ["Roughly one-third", "Double the original", "Exactly one sentence", "Identical length"],
                "answer": "Roughly one-third",
                "explanation": "A précis condenses the core ideas in one's own words to approximately one-third of the original word count.",
            },
            {
                "question": "Which element should NOT be introduced in the conclusion paragraph of a formal essay?",
                "options": [
                    "Completely new, unsupported evidence",
                    "A synthesis of main points",
                    "A restated thesis in fresh words",
                    "A closing implication or call to reflection",
                ],
                "answer": "Completely new, unsupported evidence",
                "explanation": "New arguments belong in body paragraphs, while conclusions synthesize existing points.",
            },
            {
                "question": "Why are topic sentences important at the start of body paragraphs?",
                "options": [
                    "They establish the paragraph's focus and connect it to the thesis",
                    "They add unnecessary word count",
                    "They replace transitions",
                    "They serve as footnotes",
                ],
                "answer": "They establish the paragraph's focus and connect it to the thesis",
                "explanation": "Topic sentences guide readers through the essay's logical structure.",
            },
        ],
        "Literary Devices": [
            {
                "question": "'The classroom was a beehive of activity' is an example of a:",
                "options": ["Metaphor", "Simile", "Oxymoron", "Alliteration"],
                "answer": "Metaphor",
                "explanation": "A metaphor directly equates two unlike things without using 'like' or 'as'.",
            },
            {
                "question": "Giving human emotions or actions to non-human objects (e.g., 'The wind whispered') is:",
                "options": ["Personification", "Hyperbole", "Irony", "Onomatopoeia"],
                "answer": "Personification",
                "explanation": "Personification attributes human traits to inanimate things or abstract ideas.",
            },
            {
                "question": "Which phrase demonstrates alliteration?",
                "options": [
                    "Peter Piper picked a peck",
                    "As brave as a lion",
                    "Deafening silence",
                    "The stars danced",
                ],
                "answer": "Peter Piper picked a peck",
                "explanation": "Alliteration repeats initial consonant sounds in closely connected words.",
            },
            {
                "question": "'I've told you a million times to revise your notes!' is an example of:",
                "options": ["Hyperbole", "Understatement", "Metonymy", "Allegory"],
                "answer": "Hyperbole",
                "explanation": "Hyperbole is deliberate exaggeration used for emphasis.",
            },
        ],
    },
}


def _build_four_distinct_options(correct: str, candidates: List[str]) -> List[str]:
    """Ensure exactly 4 unique options including the correct answer."""
    options: List[str] = [correct]
    for item in candidates:
        if item != correct and item not in options:
            options.append(item)
        if len(options) == 4:
            break
    random.shuffle(options)
    return options


def _generate_dynamic_math_physics_questions(subject: str, topic: str, count: int) -> List[Dict[str, Any]]:
    """Synthesize parameterized numerical MCQs so students get fresh problem variations."""
    generated: List[Dict[str, Any]] = []

    if subject == "Mathematics" and topic == "Quadratic Equations":
        for _ in range(count):
            r1 = random.randint(1, 6)
            r2 = random.randint(2, 7)
            b = -(r1 + r2)
            c = r1 * r2
            s = r1 + r2
            correct = str(s)
            candidates = [str(c), str(s - 1), str(s + 1), str(s + 2), str(-s), str(s + 3), str(c + 2)]
            options = _build_four_distinct_options(correct, candidates)
            generated.append(
                {
                    "question": f"What is the sum of the roots of the quadratic equation x² {b:+d}x {c:+d} = 0?",
                    "options": options,
                    "answer": correct,
                    "explanation": f"For ax² + bx + c = 0, sum of roots = -b/a = -({b})/1 = {s}.",
                }
            )

    elif subject == "Physics" and topic == "Laws of Motion":
        for _ in range(count):
            mass = random.randint(2, 12)
            acc = random.randint(2, 9)
            force = mass * acc
            correct = f"{force} N"
            candidates = [
                f"{mass + acc} N",
                f"{force + 4} N",
                f"{max(1, force - 3)} N",
                f"{force + 8} N",
                f"{mass * 2} N",
                f"{force + 2} N",
            ]
            options = _build_four_distinct_options(correct, candidates)
            generated.append(
                {
                    "question": f"What net force is required to accelerate a {mass} kg object at {acc} m/s²?",
                    "options": options,
                    "answer": correct,
                    "explanation": f"Using Newton's Second Law F = m × a = {mass} kg × {acc} m/s² = {force} N.",
                }
            )

    elif subject == "Physics" and topic == "Electricity & Circuits":
        for _ in range(count):
            current = random.randint(2, 8)
            resistance = random.randint(3, 12)
            voltage = current * resistance
            correct = f"{voltage} V"
            candidates = [
                f"{current + resistance} V",
                f"{voltage + 5} V",
                f"{max(2, voltage - 4)} V",
                f"{voltage + 9} V",
                f"{resistance * 2} V",
                f"{voltage + 3} V",
            ]
            options = _build_four_distinct_options(correct, candidates)
            generated.append(
                {
                    "question": f"By Ohm's Law, what voltage appears across a {resistance} Ω resistor carrying a steady {current} A current?",
                    "options": options,
                    "answer": correct,
                    "explanation": f"Ohm's Law: V = I × R = {current} A × {resistance} Ω = {voltage} V.",
                }
            )

    return generated


def _fetch_llm_questions(subject: str, topic: str, num_questions: int) -> Optional[List[Dict[str, Any]]]:
    """Optionally generate MCQs using OpenAI or Gemini if API key is configured."""
    prompt = (
        f"Generate {num_questions} high-school level multiple-choice questions on {subject} - '{topic}'. "
        "Return ONLY valid JSON array of objects with keys: "
        "'question' (string), 'options' (array of exactly 4 strings), 'answer' (exact string matching one option), "
        "'explanation' (1 concise sentence)."
    )

    raw_text = None
    if OPENAI_API_KEY:
        try:
            payload = json.dumps(
                {
                    "model": "gpt-4o-mini",
                    "messages": [
                        {"role": "system", "content": "You output strictly valid JSON arrays of MCQs."},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.4,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=payload,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {OPENAI_API_KEY}"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw_text = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
        except Exception:
            raw_text = None
    elif GEMINI_API_KEY:
        try:
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={GEMINI_API_KEY}"
            )
            payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw_text = json.loads(resp.read().decode("utf-8"))["candidates"][0]["content"]["parts"][0]["text"]
        except Exception:
            raw_text = None

    if not raw_text:
        return None

    # Clean markdown fences if present
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()

    try:
        items = json.loads(cleaned)
        valid: List[Dict[str, Any]] = []
        for q in items:
            if (
                isinstance(q, dict)
                and isinstance(q.get("question"), str)
                and isinstance(q.get("options"), list)
                and len(q["options"]) == 4
                and q.get("answer") in q["options"]
            ):
                valid.append(
                    {
                        "question": q["question"].strip(),
                        "options": [str(o) for o in q["options"]],
                        "answer": str(q["answer"]),
                        "explanation": str(q.get("explanation", "Review the core concept for this topic.")),
                    }
                )
        return valid[:num_questions] if len(valid) >= 2 else None
    except Exception:
        return None


def generate_quiz(
    subject: str,
    topic: str,
    num_questions: int = 4,
    use_external_llm: bool = False,
) -> Dict[str, Any]:
    """Generate a quiz with 4-option MCQs for the selected subject and topic."""
    num_questions = max(3, min(6, int(num_questions)))

    if use_external_llm and (OPENAI_API_KEY or GEMINI_API_KEY):
        llm_qs = _fetch_llm_questions(subject, topic, num_questions)
        if llm_qs:
            return {
                "subject": subject,
                "topic": topic,
                "questions": llm_qs,
                "generator_mode": "External LLM API",
            }

    # Local curated + algorithmic question synthesis
    subj_bank = CURATED_QUESTION_BANK.get(subject, {})
    topic_pool = [dict(q) for q in subj_bank.get(topic, [])]

    # Add dynamic numerical variations when available
    dynamic_qs = _generate_dynamic_math_physics_questions(subject, topic, count=2)
    combined = dynamic_qs + topic_pool

    # Fallback if a custom subject/topic was added by the student
    if not combined:
        for _, t_qs in subj_bank.items():
            combined.extend([dict(q) for q in t_qs])

    random.shuffle(combined)
    selected = combined[:num_questions]

    # Shuffle options on curated items so correct answer isn't always option A
    final_questions: List[Dict[str, Any]] = []
    for idx, q in enumerate(selected, start=1):
        opts = list(q["options"])
        random.shuffle(opts)
        final_questions.append(
            {
                "id": idx,
                "question": q["question"],
                "options": opts,
                "answer": q["answer"],
                "explanation": q["explanation"],
            }
        )

    return {
        "subject": subject,
        "topic": topic,
        "questions": final_questions,
        "generator_mode": "Local Curriculum Bank + Parametric Synthesis",
    }


def evaluate_quiz(questions: List[Dict[str, Any]], user_answers: Dict[int, str]) -> Dict[str, Any]:
    """Grade submitted answers and return detailed score and explanations."""
    total = len(questions)
    correct_count = 0
    breakdown: List[Dict[str, Any]] = []

    for idx, q in enumerate(questions):
        selected = user_answers.get(idx)
        correct_ans = q["answer"]
        is_correct = selected == correct_ans
        if is_correct:
            correct_count += 1
        breakdown.append(
            {
                "number": idx + 1,
                "question": q["question"],
                "selected": selected if selected else "Not answered",
                "correct_answer": correct_ans,
                "is_correct": is_correct,
                "explanation": q["explanation"],
            }
        )

    pct = round((correct_count / max(1, total)) * 100.0, 1)
    return {
        "score": correct_count,
        "max_score": total,
        "percentage": pct,
        "breakdown": breakdown,
    }
