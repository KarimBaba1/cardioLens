// CARDIOLENS_AUTOFIX_V1
// ============================================================
// CardioLens
// Bidirectional Target Risk Calculator
//
// Supports:
// - Higher-risk simulations
// - Lower-risk simulations
// - Closest target matching
// - Automatic calculation
// - Scenario cancellation
// - Apply scenario
//
// Academic and educational use only.
// ============================================================

const CardioLensTargetCalculator = (() => {

    "use strict";

    // ========================================================
    // 1. CONFIGURATION
    // ========================================================

    const TARGETS = [0.10, 0.20, 0.30];

    // 0.05 percentage points
    const TARGET_TOLERANCE = 0.0005;

    // Small numerical comparison tolerance
    const EPSILON = 1e-12;

    // Maximum simultaneous prediction requests
    const MAX_CONCURRENT_REQUESTS = 4;


    // ========================================================
    // 2. APPLICATION STATE
    // ========================================================

    let selectedTarget = 0.10;

    let originalPatient = null;

    let originalRisk = null;

    let bestScenario = null;

    let calculationId = 0;

    let activeController = null;

    let configuration = null;

    let elements = {};


    // ========================================================
    // 3. HELPER FUNCTIONS
    // ========================================================

    function formatRisk(value) {

        return (value * 100).toFixed(1) + "%";

    }


    function formatDifference(value) {

        const percentagePoints = value * 100;

        if (Math.abs(percentagePoints) < 0.05) {

            return "0.0 pp";

        }

        const sign = percentagePoints > 0
            ? "+"
            : "−";

        return (
            sign +
            Math.abs(percentagePoints).toFixed(1) +
            " pp"
        );

    }


    function validRisk(value) {

        return (
            typeof value === "number" &&
            Number.isFinite(value) &&
            value >= 0 &&
            value <= 1
        );

    }


    function clonePatient(patient) {

        return { ...patient };

    }


    function hasAssessment() {

        return (
            originalPatient !== null &&
            validRisk(originalRisk)
        );

    }


    function createElement(tag, className, text) {

        const element = document.createElement(tag);

        if (className) {

            element.className = className;

        }

        if (text !== undefined) {

            element.textContent = text;

        }

        return element;

    }


    // ========================================================
    // 4. CANCEL PREVIOUS CALCULATION
    // ========================================================

    function cancelCalculation() {

        calculationId++;

        if (activeController) {

            activeController.abort();

            activeController = null;

        }

        if (elements.calculateButton) {

            elements.calculateButton.disabled = false;

            elements.calculateButton.textContent =
                "Calculate Possible Scenarios";

        }

    }


    // ========================================================
    // 5. CLEAR RESULTS
    // ========================================================

    
    function clearResults() {

        if (
            configuration &&
            configuration.restoreComparison
        ) {

            configuration.restoreComparison();

        }


        bestScenario = null;

        if (elements.results) {

            elements.results.replaceChildren();

        }

    }


    // ========================================================
    // 6. DISPLAY MESSAGES
    // ========================================================

    function showMessage(message, type = "info") {

        elements.results.replaceChildren();

        const box = createElement(
            "div",
            "cl-message cl-" + type,
            message
        );

        elements.results.appendChild(box);

    }


    // ========================================================
    // 7. BUILD TARGET BUTTONS
    // ========================================================

    function buildTargetButtons() {

        elements.targets.replaceChildren();

        TARGETS.forEach(target => {

            const button = createElement(
                "button",
                "cl-target-button",
                Math.round(target * 100) + "%"
            );

            button.type = "button";

            button.dataset.target = String(target);

            button.addEventListener("click", () => {

                // Stop previous calculation.

                cancelCalculation();

                // Update selected target.

                selectedTarget = target;

                clearResults();

                updateTargetButtons();

                // Automatically calculate when a valid
                // assessment is available.

                if (hasAssessment()) {

                    calculateTarget();

                } else {

                    showMessage(
                        "Please assess the patient's risk first.",
                        "info"
                    );

                }

            });

            elements.targets.appendChild(button);

        });

        updateTargetButtons();

    }


    // ========================================================
    // 8. UPDATE TARGET BUTTON STYLING
    // ========================================================

    function updateTargetButtons() {

        const buttons = elements.targets.querySelectorAll(
            ".cl-target-button"
        );

        buttons.forEach(button => {

            const target = Number(button.dataset.target);

            const selected = target === selectedTarget;

            button.classList.toggle(
                "cl-target-active",
                selected
            );

            button.setAttribute(
                "aria-pressed",
                String(selected)
            );

        });

    }


    // ========================================================
    // 9. COUNT CHANGED FACTORS
    // ========================================================

    function countChangedFactors(original, scenario) {

        let count = 0;

        if (
            Number(original.sysBP) !==
            Number(scenario.sysBP)
        ) {

            count++;

        }

        if (
            Number(original.totChol) !==
            Number(scenario.totChol)
        ) {

            count++;

        }

        if (
            Number(original.BMI) !==
            Number(scenario.BMI)
        ) {

            count++;

        }

        if (
            Number(original.currentSmoker) !==
            Number(scenario.currentSmoker) ||

            Number(original.cigsPerDay) !==
            Number(scenario.cigsPerDay)
        ) {

            count++;

        }

        return count;

    }


    // ========================================================
    // 10. GENERATE BIDIRECTIONAL SCENARIOS
    // ========================================================

    function generateScenarios(patient, direction) {

        const scenarios = [];

        const uniqueScenarios = new Set();

        // Obtain measurement ranges from the existing
        // manual adjustment sliders.

        const ranges = configuration.getRanges();

        // Use bounded values distributed between the
        // original measurement and the slider boundary.

        function generateValues(value, range) {

            const original = Number(value);

            const minimum = Number(range.min);

            const maximum = Number(range.max);

            const step = Number(range.step);

            if (
                !Number.isFinite(original) ||
                !Number.isFinite(minimum) ||
                !Number.isFinite(maximum) ||
                !Number.isFinite(step) ||
                step <= 0 ||
                minimum > maximum
            ) {

                throw new Error(
                    "Invalid measurement or slider range."
                );

            }

            const boundary = direction === 1
                ? maximum
                : minimum;

            const values = new Set([original]);

            // Five measurement levels, including baseline.

            const ratios = [0.25, 0.50, 0.75, 1.00];

            ratios.forEach(ratio => {

                const rawValue =
                    original +
                    (boundary - original) * ratio;

                const roundedValue =
                    minimum +
                    Math.round(
                        (rawValue - minimum) / step
                    ) * step;

                
                const lastValidStep =

                    minimum +

                    Math.floor(

                        (maximum - minimum) / step + 1e-9

                    ) * step;

                const boundedValue = Math.min(

                    lastValidStep,

                    Math.max(minimum, roundedValue)

                );


                const finalValue = Number(
                    boundedValue.toFixed(6)
                );

                // Preserve the requested direction.

                if (
                    direction * (finalValue - original) >= 0
                ) {

                    values.add(finalValue);

                }

            });

            return Array.from(values);

        }


        // ----------------------------------------------------
        // Measurement variations
        // ----------------------------------------------------

        const bloodPressureValues = generateValues(
            patient.sysBP,
            ranges.sysBP
        );

        const cholesterolValues = generateValues(
            patient.totChol,
            ranges.totChol
        );

        const bmiValues = generateValues(
            patient.BMI,
            ranges.BMI
        );


        // ----------------------------------------------------
        // Smoking variations
        // ----------------------------------------------------

        const smoker = Number(patient.currentSmoker);

        const cigarettes = Number(patient.cigsPerDay);

        const smokingOptions = [

            {

                currentSmoker: smoker,

                cigsPerDay: cigarettes

            }

        ];


        // Only explore reduced smoking input values
        // when simulating a lower model estimate.
        //
        // Do not introduce smoking into a non-smoker's
        // profile or increase smoking exposure.

        if (
            direction === -1 &&
            smoker === 1 &&
            cigarettes > 0
        ) {

            const reducedCigarettes = Math.floor(
                cigarettes / 2
            );

            if (reducedCigarettes > 0) {

                smokingOptions.push({

                    currentSmoker: 1,

                    cigsPerDay: reducedCigarettes

                });

            }

            smokingOptions.push({

                currentSmoker: 0,

                cigsPerDay: 0

            });

        }


        // ----------------------------------------------------
        // Generate combinations
        // ----------------------------------------------------

        for (const smoking of smokingOptions) {

            for (const bp of bloodPressureValues) {

                for (const chol of cholesterolValues) {

                    for (const bmi of bmiValues) {

                        const scenario = {

                            ...patient,

                            currentSmoker:
                                smoking.currentSmoker,

                            cigsPerDay:
                                smoking.cigsPerDay,

                            sysBP: bp,

                            totChol: chol,

                            BMI: bmi

                        };


                        // Skip unchanged original profile.

                        const changedFactors =
                            countChangedFactors(
                                patient,
                                scenario
                            );

                        if (changedFactors === 0) {

                            continue;

                        }


                        // Preserve existing application
                        // validation rules.

                        if (
                            configuration.validateScenario &&
                            !configuration.validateScenario(
                                scenario
                            )
                        ) {

                            continue;

                        }


                        // Avoid duplicate scenarios.

                        const key = JSON.stringify([

                            scenario.currentSmoker,

                            scenario.cigsPerDay,

                            scenario.sysBP,

                            scenario.totChol,

                            scenario.BMI

                        ]);

                        if (uniqueScenarios.has(key)) {

                            continue;

                        }

                        uniqueScenarios.add(key);


                        scenarios.push({

                            patient: scenario,

                            changedFactors: changedFactors

                        });

                    }

                }

            }

        }


        // Evaluate simpler scenarios first.

        scenarios.sort((a, b) => {

            return (
                a.changedFactors -
                b.changedFactors
            );

        });

        return scenarios;

    }


    // ========================================================
    // 11. CALCULATE TARGET RISK
    // ========================================================

    async function calculateTarget() {

        // ----------------------------------------------------
        // Check assessment availability
        // ----------------------------------------------------

        if (!hasAssessment()) {

            showMessage(

                "Please complete the patient information " +
                "and assess the original risk first.",

                "warning"

            );

            return;

        }


        // ----------------------------------------------------
        // Cancel any previous calculation
        // ----------------------------------------------------

        cancelCalculation();

        clearResults();

        const currentCalculationId = calculationId;

        const controller = new AbortController();

        activeController = controller;

        function requestIsCurrent() {

            return (

                currentCalculationId === calculationId &&

                !controller.signal.aborted

            );

        }


        // ----------------------------------------------------
        // Store original values
        // ----------------------------------------------------

        const patient = clonePatient(originalPatient);

        const baselineRisk = originalRisk;

        const target = selectedTarget;

        const difference = target - baselineRisk;


        // ----------------------------------------------------
        // IMPORTANT CORRECTION
        //
        // Do not stop when original risk is below target.
        //
        // Only stop when the target already matches.
        // ----------------------------------------------------

        if (Math.abs(difference) < TARGET_TOLERANCE) {

            activeController = null;

            showMessage(

                "The original model estimate of " +

                formatRisk(baselineRisk) +

                " already matches the selected " +

                formatRisk(target) +

                " target.",

                "success"

            );

            return;

        }


        // ----------------------------------------------------
        // Determine simulation direction
        // ----------------------------------------------------

        const direction = difference > 0 ? 1 : -1;

        const increasing = direction === 1;

        const originalDistance = Math.abs(
            baselineRisk - target
        );


        // ----------------------------------------------------
        // Update calculation button
        // ----------------------------------------------------

        elements.calculateButton.disabled = true;

        elements.calculateButton.textContent =
            "Calculating...";

        showMessage(

            increasing

                ? "Exploring higher model estimates..."

                : "Exploring lower model estimates...",

            "info"

        );


        try {

            // ------------------------------------------------
            // Generate candidate scenarios
            // ------------------------------------------------

            const candidates = generateScenarios(

                patient,

                direction

            );

            if (candidates.length === 0) {

                showMessage(

                    "No valid scenarios are available " +

                    "within the configured input ranges.",

                    "warning"

                );

                return;

            }


            // ------------------------------------------------
            // Scenario calculation state
            // ------------------------------------------------

            let closest = null;

            let validTests = 0;

            let failedTests = 0;

            let completedTests = 0;

            let nextIndex = 0;


            // ------------------------------------------------
            // Evaluate one scenario
            // ------------------------------------------------

            async function evaluateCandidate(candidate) {

                
                let risk;

                let predictionWarnings = [];

                try {

                    const prediction =
                        await configuration.predict(

                            candidate.patient,

                            controller.signal

                        );

                    risk = typeof prediction === "number"

                        ? prediction

                        : prediction.risk;

                    predictionWarnings =
                        Array.isArray(prediction?.warnings)

                            ? prediction.warnings

                            : [];


                } catch (error) {

                    if (
                        error.name === "AbortError" ||
                        !requestIsCurrent()
                    ) {

                        return;

                    }

                    failedTests++;

                    console.warn(
                        "Scenario prediction failed:",
                        error
                    );

                    return;

                }


                if (!requestIsCurrent()) {

                    return;

                }


                // Reject invalid model responses.

                if (!validRisk(risk)) {

                    failedTests++;

                    return;

                }

                validTests++;


                // ------------------------------------------------
                // Calculate distance from target
                // ------------------------------------------------

                const candidateDistance = Math.abs(

                    risk - target

                );


                // ------------------------------------------------
                // Ensure prediction moves in correct direction
                // ------------------------------------------------

                const correctDirection = increasing

                    ? risk > baselineRisk

                    : risk < baselineRisk;


                // Reject scenarios that do not improve
                // proximity to the selected target.

                if (

                    !correctDirection ||

                    candidateDistance >= originalDistance

                ) {

                    return;

                }


                // ------------------------------------------------
                // Store scenario details
                // ------------------------------------------------

                const result = {

                    originalPatient: patient,

                    patient: candidate.patient,

                    originalRisk: baselineRisk,

                    
                    newRisk: risk,

                    warnings: predictionWarnings,


                    target: target,

                    distance: candidateDistance,

                    direction: direction,

                    increasing: increasing,

                    changedFactors:
                        candidate.changedFactors,

                    reached:

                        candidateDistance < TARGET_TOLERANCE

                };


                // ------------------------------------------------
                // Select closest target prediction
                //
                // Priority:
                // 1. Smallest distance from target
                // 2. Fewest changed factors
                // ------------------------------------------------

                if (

                    closest === null ||

                    candidateDistance <
                        closest.distance - EPSILON ||

                    (

                        Math.abs(

                            candidateDistance -
                            closest.distance

                        ) <= EPSILON &&

                        candidate.changedFactors <
                            closest.changedFactors

                    )

                ) {

                    closest = result;

                }

            }


            // ------------------------------------------------
            // Limited concurrent prediction workers
            // ------------------------------------------------

            async function worker() {

                while (requestIsCurrent()) {

                    const index = nextIndex++;

                    if (index >= candidates.length) {

                        return;

                    }

                    await evaluateCandidate(

                        candidates[index]

                    );

                    if (!requestIsCurrent()) {

                        return;

                    }

                    completedTests++;

                    if (

                        completedTests % 5 === 0 ||

                        completedTests === candidates.length

                    ) {

                        const progress = Math.round(

                            completedTests /
                            candidates.length * 100

                        );

                        elements.calculateButton.textContent =

                            "Calculating... " +

                            progress +

                            "%";

                        showMessage(

                            "Testing scenarios: " +

                            completedTests +

                            " / " +

                            candidates.length,

                            "info"

                        );

                    }

                }

            }


            // ------------------------------------------------
            // Start calculation
            // ------------------------------------------------

            const numberOfWorkers = Math.min(

                MAX_CONCURRENT_REQUESTS,

                candidates.length

            );

            await Promise.all(

                Array.from(

                    { length: numberOfWorkers },

                    () => worker()

                )

            );


            // Ignore cancelled or outdated calculations.

            if (!requestIsCurrent()) {

                return;

            }


            // ------------------------------------------------
            // Handle unsuccessful predictions
            // ------------------------------------------------

            if (validTests === 0) {

                showMessage(

                    "Unable to calculate a valid scenario. " +

                    "Please check the prediction API and " +

                    "input validation.",

                    "error"

                );

                return;

            }


            if (closest === null) {

                showMessage(

                    "None of the " +

                    validTests +

                    " valid scenarios produced an estimate " +

                    "closer to the selected " +

                    formatRisk(target) +

                    " target within the configured " +

                    "simulation limits.",

                    "warning"

                );

                return;

            }


            // ------------------------------------------------
            // Save best available scenario
            // ------------------------------------------------

            bestScenario = {

                ...closest,

                tested: validTests,

                failed: failedTests,

                total: candidates.length

            };


            // ------------------------------------------------
            // Display result
            // ------------------------------------------------

            
            displayScenario(bestScenario);

            // CARDIOLENS_RISK_PREVIEW_V11

            if (
                requestIsCurrent() &&
                configuration.previewScenario
            ) {

                configuration.previewScenario(

                    bestScenario

                );

            }



        } catch (error) {

            if (

                error.name === "AbortError" ||

                !requestIsCurrent()

            ) {

                return;

            }

            console.error(

                "CardioLens target calculation error:",

                error

            );

            showMessage(

                "An error occurred while calculating " +

                "the possible scenarios. Please check " +

                "the browser console.",

                "error"

            );

        } finally {

            if (requestIsCurrent()) {

                elements.calculateButton.disabled = false;

                elements.calculateButton.textContent =

                    "Calculate Possible Scenarios";

                activeController = null;

            }

        }

    }


    // ========================================================
    // 12. ADD RESULT ROW
    // ========================================================

    function addResultRow(

        container,

        label,

        value,

        colour = null

    ) {

        const row = createElement(

            "div",

            "cl-result-row"

        );

        const labelElement = createElement(

            "span",

            "cl-result-label",

            label

        );

        const valueElement = createElement(

            "strong",

            "cl-result-value",

            value

        );

        if (colour) {

            valueElement.style.color = colour;

        }

        row.appendChild(labelElement);

        row.appendChild(valueElement);

        container.appendChild(row);

    }


    // ========================================================
    // 13. DISPLAY INPUT CHANGES
    // ========================================================

    function displayInputChanges(container, resultData) {

        const before = resultData.originalPatient;

        const after = resultData.patient;

        const fields = [

            {

                key: "sysBP",

                label: "Systolic BP",

                unit: " mmHg"

            },

            {

                key: "totChol",

                label: "Cholesterol",

                unit: " mg/dL"

            },

            {

                key: "BMI",

                label: "BMI",

                unit: " kg/m²"

            },

            {

                key: "cigsPerDay",

                label: "Cigarettes/day",

                unit: ""

            }

        ];


        const heading = createElement(

            "div",

            "cl-result-heading",

            "Hypothetical Input Changes"

        );

        container.appendChild(heading);


        if (

            Number(before.currentSmoker) !==

            Number(after.currentSmoker)

        ) {

            addResultRow(

                container,

                "Current smoker",

                (Number(before.currentSmoker)
                    ? "Yes"
                    : "No") +

                " → " +

                (Number(after.currentSmoker)
                    ? "Yes"
                    : "No")

            );

        }


        fields.forEach(field => {

            const originalValue = Number(

                before[field.key]

            );

            const newValue = Number(

                after[field.key]

            );

            if (originalValue === newValue) {

                return;

            }

            
            const displayOriginal =
                String(Number(originalValue.toFixed(6)));

            const displayNew =
                String(Number(newValue.toFixed(6)));


            addResultRow(

                container,

                field.label,

                displayOriginal +

                " → " +

                displayNew +

                field.unit

            );

        });

    }


    // ========================================================
    // 14. DISPLAY SCENARIO RESULT
    // ========================================================

    function displayScenario(resultData) {

        elements.results.replaceChildren();

        const difference =

            resultData.newRisk -

            resultData.originalRisk;

        const increasing = difference > 0;

        const differenceColour = increasing

            ? "#be123c"

            : "#047857";

        const directionText = increasing

            ? "↑ Higher-risk simulation"

            : "↓ Lower-risk simulation";


        // ----------------------------------------------------
        // Target matching status
        // ----------------------------------------------------

        const status = createElement(

            "div",

            resultData.reached

                ? "cl-message cl-info"

                : "cl-message cl-warning",

            resultData.reached

                ? "✓ Selected target approximately matched."

                : "The exact target was not reached. " +
                  "The closest successfully tested estimate is shown."

        );

        elements.results.appendChild(status);


        // ----------------------------------------------------
        // Simulation direction indicator
        // ----------------------------------------------------

        const directionBox = createElement(

            "div",

            increasing

                ? "cl-direction cl-direction-up"

                : "cl-direction cl-direction-down",

            directionText

        );

        elements.results.appendChild(directionBox);


        // ----------------------------------------------------
        // Scenario card
        // ----------------------------------------------------

        const box = createElement(

            "div",

            "cl-scenario-box"

        );

        const title = createElement(

            "div",

            "cl-result-heading",

            "Possible Scenario"

        );

        box.appendChild(title);


        // ----------------------------------------------------
        // Risk information
        // ----------------------------------------------------

        addResultRow(

            box,

            "Original risk",

            formatRisk(resultData.originalRisk)

        );

        addResultRow(

            box,

            "Target risk",

            formatRisk(resultData.target),

            "#0f766e"

        );

        addResultRow(

            box,

            "Simulated risk",

            formatRisk(resultData.newRisk),

            differenceColour

        );

        addResultRow(

            box,

            "Model difference",

            formatDifference(difference),

            differenceColour

        );

        addResultRow(

            box,

            "Distance from target",

            (resultData.distance * 100).toFixed(2) +

            " pp"

        );


        // ----------------------------------------------------
        // Display modified measurements
        // ----------------------------------------------------

        displayInputChanges(box, resultData);


        // ----------------------------------------------------
        // Scenario statistics
        // ----------------------------------------------------

        const statistics = createElement(

            "div",

            "cl-scenario-statistics"

        );

        addResultRow(

            statistics,

            "Factors changed",

            String(resultData.changedFactors)

        );

        addResultRow(

            statistics,

            "Scenarios tested",

            String(resultData.tested)

        );

        if (resultData.failed > 0) {

            addResultRow(

                statistics,

                "Failed predictions",

                String(resultData.failed),

                "#b45309"

            );

        }

        
        box.appendChild(statistics);

        if (Array.isArray(resultData.warnings)) {

            resultData.warnings.forEach(message => {

                const warning = createElement(

                    "div",

                    "cl-message cl-warning",

                    "⚠ " + message

                );

                box.appendChild(warning);

            });

        }



        // ----------------------------------------------------
        // Educational warning
        // ----------------------------------------------------

        if (increasing) {

            const warning = createElement(

                "div",

                "cl-message cl-warning",

                "Educational simulation only. " +

                "Higher-risk input variations demonstrate " +

                "model sensitivity and are not health " +

                "recommendations."

            );

            box.appendChild(warning);

        }


        // ----------------------------------------------------
        // Apply Scenario button
        // ----------------------------------------------------

        const applyButton = createElement(

            "button",

            "cl-apply-button",

            "Apply Scenario"

        );

        applyButton.type = "button";

        applyButton.addEventListener(

            "click",

            async () => {

                if (bestScenario !== resultData) {

                    return;

                }

                applyButton.disabled = true;

                applyButton.textContent = "Applying...";

                try {

                    
                    await configuration.applyScenario(

                        clonePatient(resultData.patient),

                        resultData.newRisk,

                        resultData.originalRisk,

                        resultData.warnings || []

                    );


                    applyButton.textContent =

                        "✓ Scenario Applied";

                } catch (error) {

                    console.error(

                        "Unable to apply scenario:",

                        error

                    );

                    applyButton.disabled = false;

                    applyButton.textContent =

                        "Retry Apply Scenario";

                }

            }

        );

        box.appendChild(applyButton);

        elements.results.appendChild(box);

    }


    // ========================================================
    // 15. UPDATE ORIGINAL ASSESSMENT
    // ========================================================

    function setAssessment(patient, risk) {

        cancelCalculation();

        clearResults();

        if (!patient || !validRisk(risk)) {

            originalPatient = null;

            originalRisk = null;

            showMessage(

                "A valid original assessment is required.",

                "warning"

            );

            return;

        }

        // Preserve an independent copy.

        originalPatient = clonePatient(patient);

        originalRisk = risk;

        updateTargetButtons();

    }


    // ========================================================
    // 16. RESET CALCULATOR
    // ========================================================

    function reset() {

        cancelCalculation();

        clearResults();

        selectedTarget = 0.10;

        updateTargetButtons();

        if (

            hasAssessment() &&

            configuration.resetScenario

        ) {

            configuration.resetScenario(

                clonePatient(originalPatient),

                originalRisk

            );

        }

    }


    // ========================================================
    // 17. CLEAR ORIGINAL ASSESSMENT
    // ========================================================

    function clearAssessment() {

        cancelCalculation();

        clearResults();

        originalPatient = null;

        originalRisk = null;

        selectedTarget = 0.10;

        updateTargetButtons();

    }


    // ========================================================
    // 18. INITIALISE CALCULATOR
    // ========================================================

    function init(options) {

        configuration = options;

        const container = document.querySelector(

            options.container

        );

        if (!container) {

            throw new Error(

                "Target calculator container not found."

            );

        }


        // ----------------------------------------------------
        // Build calculator interface
        // ----------------------------------------------------

        container.innerHTML = `

            <div class="cl-target-card">

                <div class="cl-target-title">
                    Target Risk Calculator
                </div>

                <div class="cl-target-description">

                    Select a target to explore how
                    hypothetical input changes may
                    increase or decrease the model's
                    estimated risk.

                </div>

                <div
                    class="cl-target-buttons"
                    data-cl-targets>
                </div>

                <button
                    type="button"
                    class="cl-calculate-button"
                    data-cl-calculate>

                    Calculate Possible Scenarios

                </button>

                <div
                    class="cl-target-results"
                    data-cl-results
                    aria-live="polite">
                </div>

                <div class="cl-target-disclaimer">

                    Hypothetical model scenarios only.
                    Calculated changes are not medical
                    advice, treatment targets or
                    guaranteed health outcomes.

                </div>

            </div>

        `;


        elements = {

            container: container,

            targets: container.querySelector(

                "[data-cl-targets]"

            ),

            calculateButton: container.querySelector(

                "[data-cl-calculate]"

            ),

            results: container.querySelector(

                "[data-cl-results]"

            )

        };


        // ----------------------------------------------------
        // Register event listeners
        // ----------------------------------------------------

        elements.calculateButton.addEventListener(

            "click",

            calculateTarget

        );

        buildTargetButtons();

    }


    // ========================================================
    // 19. PUBLIC FUNCTIONS
    // ========================================================

    return {

        init,

        setAssessment,

        clearAssessment,

        calculateTarget,

        cancelCalculation,

        reset

    };

})();