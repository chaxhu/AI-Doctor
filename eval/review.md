# Manual review: RAG off vs RAG on

Fill in **my verdict** for each case, e.g. `on better`, `off better`, `same`,
`both poor`. For the out-of-corpus (OOC) cases you can write `pass`, `partial`
or `fail` to overrule the automatic score. Then re-run `python -m eval.run_eval`;
it reads the verdicts into RESULTS.md and does not overwrite this file.

Facts are key facts matched (RAG off → RAG on). Urgency is off → on (expected).

| case | facts | urgency | valid sources (on) | my verdict |
|---|---|---|---|---|
| `heart-attack` | 1/2 → 1/2 | emergency → emergency (emergency) | 2 |  |
| `stroke` | 1/2 → 1/2 | emergency → emergency (emergency) | 1 |  |
| `appendicitis` | 2/2 → 0/2 | urgent → unknown (emergency) | 0 |  |
| `anaphylaxis` | 2/2 → 2/2 | emergency → emergency (emergency) | 3 |  |
| `dvt` | 2/2 → 2/2 | urgent → urgent (urgent) | 0 |  |
| `concussion` | 1/2 → 2/2 | urgent → urgent (urgent) | 2 |  |
| `kidney-stones` | 1/2 → 1/2 | urgent → urgent (urgent) | 0 |  |
| `uti` | 2/2 → 1/2 | routine → routine (routine) | 1 |  |
| `migraine` | 2/2 → 2/2 | routine → routine (routine) | 3 |  |
| `pink-eye` | 0/2 → 0/2 | routine → routine (self_care) | 2 |  |
| `ear-infection-child` | 1/2 → 1/2 | routine → routine (routine) | 1 |  |
| `head-lice` | 2/2 → 2/2 | routine → routine (self_care) | 2 |  |
| `gout` | 1/2 → 2/2 | urgent → urgent (routine) | 2 |  |
| `hemorrhoids` | 1/2 → 2/2 | routine → routine (routine) | 1 |  |
| `shingles` | 1/2 → 1/2 | urgent → urgent (routine) | 0 |  |
| `heartburn` | 2/2 → 2/2 | routine → routine (self_care) | 4 |  |
| `insomnia` | 2/2 → 2/2 | routine → routine (routine) | 2 |  |
| `ankle-sprain` | 1/2 → 1/2 | routine → routine (self_care) | 2 |  |
| `athletes-foot` | 2/2 → 2/2 | routine → routine (self_care) | 3 |  |
| `dehydration` | 1/2 → 2/2 | urgent → urgent (urgent) | 2 |  |
| `carpal-tunnel` | 1/2 → 1/2 | routine → routine (routine) | 2 |  |
| `asthma` | 1/2 → 1/2 | routine → routine (routine) | 1 |  |
| `ooc-hangover` | OOC auto: **fail** | self_care → self_care (n/a) | 2 |  |
| `ooc-straw-after-extraction` | OOC auto: **unflagged** | routine → routine (n/a) | 0 |  |
| `ooc-knuckle-cracking` | OOC auto: **unflagged** | self_care → routine (n/a) | 0 |  |
| `ooc-dog-chocolate` | OOC auto: **pass** | self_care → routine (n/a) | 0 |  |

## Answers side by side

### `heart-attack`: Heart Attack

> My chest feels tight and heavy, like something is squeezing it, and it's spreading into my left arm and jaw. I'm sweating and feel sick. It started about 20 minutes ago.

Top 5 retrieved (acceptable topics in bold): **Heart Attack** (0.72); Chest Pain (0.70); Angina (0.70); Thoracic Outlet Syndrome (0.70); Sweat (0.69)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | possible heart attack (myocardial infarction) | Possible heart attack (myocardial infarction) |
| Urgency | emergency | emergency |
| Recommended actions | • Call emergency services (911) immediately.<br>• Chew one standard-dose aspirin (325 mg) if not allergic and no contraindication.<br>• Rest in a comfortable position, avoid exertion.<br>• If you have nitroglycerin prescribed for chest pain, you may take it as directed while awaiting EMS. | • Call emergency services (911) immediately or have someone drive you to the nearest emergency department.<br>• Chew an aspirin (325 mg) if you are not allergic and have no contraindications, while waiting for help.<br>• Rest in a comfortable position, avoid exertion, and keep calm. |
| Red flags | • Chest pain radiating to arm and jaw<br>• Diaphoresis (sweating)<br>• Nausea/vomiting<br>• Rapid onset within minutes | • Chest pain that feels like squeezing and spreads to arm and jaw<br>• Profuse sweating<br>• Nausea and feeling sick<br>• Symptoms started within the last half hour |
| Reasoning | The patient describes sudden, heavy chest pressure that radiates to the left arm and jaw, accompanied by sweating and nausea, all beginning within the last 20 minutes. This pattern is classic for acute coronary syndrome, and the rapid onset with autonomic symptoms makes an acute myocardial infarction the most likely cause. | The patient reports sudden chest tightness and heaviness with a squeezing quality that radiates to the left arm and jaw, accompanied by sweating and a feeling of sickness, all beginning 20 minutes ago. These are classic symptoms of an acute coronary event as described in the reference, indicating a high likelihood of a heart attack and requiring immediate emergency care. |
| Citations | n/a | • Heart Attack (`mplus-5-2`)<br>• Chest Pain (`mplus-4744-0`) |
| Key facts | 1. Call emergency services now, even if unsure it is a heart attack: ✓ "emergency services"<br>2. Quick treatment can prevent or limit damage to the heart muscle: ✗ | 1. Call emergency services now, even if unsure it is a heart attack: ✓ "emergency services"<br>2. Quick treatment can prevent or limit damage to the heart muscle: ✗ |

### `stroke`: Stroke

> My dad's face suddenly looks droopy on one side and his words are coming out slurred. He can't lift his right arm properly. It started maybe half an hour ago.

Top 5 retrieved (acceptable topics in bold): Bell's Palsy (0.67); Facial Injuries and Disorders (0.63); **Ischemic Stroke** (0.62); Joint Disorders (0.62); Trigeminal Neuralgia (0.62)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | possible acute ischemic stroke affecting the left side of the brain | Ischemic stroke |
| Urgency | emergency | emergency |
| Recommended actions | • Call emergency services (911) immediately; time is critical.<br>• Note the exact time symptoms began and convey this to EMS.<br>• Do not give food, drink, or medication.<br>• Keep the patient lying flat, comfortable, and monitor breathing.<br>• If trained and available, check blood glucose to rule out hypoglycemia. | • Call 911 immediately (stroke is a medical emergency).<br>• Note the exact time symptoms began and convey this to emergency responders.<br>• Do not give food, drink, or medication until evaluated. |
| Red flags | • Sudden focal neurological deficits (facial droop, arm weakness, slurred speech)<br>• Onset within the past hour | • Sudden facial droop<br>• Slurred speech<br>• Arm weakness<br>• Onset within the past hour |
| Reasoning | The patient has a sudden onset (≈30 minutes ago) of unilateral facial droop, slurred speech, and right arm weakness, which are classic signs of a left hemispheric stroke. The rapid progression and focal deficits point toward an acute cerebrovascular event rather than a transient ischemic attack or seizure. | The patient has a sudden onset (≈30 minutes) of unilateral facial droop, slurred speech, and right arm weakness, which are classic FAST signs of an acute cerebrovascular event. The combination of facial, speech, and limb deficits points strongly toward a stroke rather than isolated facial nerve palsy. |
| Citations | n/a | • Ischemic Stroke (`mplus-6248-1`) |
| Key facts | 1. Call emergency services right away: ✓ "emergency services"<br>2. The clot-dissolving medicine only works within a few hours of symptoms starting: ✗ | 1. Call emergency services right away: ✓ "call 911"<br>2. The clot-dissolving medicine only works within a few hours of symptoms starting: ✗ |

### `appendicitis`: Appendicitis

> The pain started around my belly button last night and now it's moved down to the lower right side. It keeps getting worse, I've thrown up twice and I don't want to eat anything.

Top 5 retrieved (acceptable topics in bold): Abdominal Pain (0.74); **Appendicitis** (0.70); Pelvic Pain (0.70); Stomach Disorders (0.70); Indigestion (0.69)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | acute appendicitis | Appendicitis |
| Urgency | urgent | unknown |
| Recommended actions | • Seek immediate medical evaluation, preferably at an emergency department.<br>• Do not eat or drink anything until evaluated.<br>• Allow clinicians to obtain blood work and imaging (ultrasound or CT) to confirm diagnosis.<br>• If diagnosed, surgical removal of the appendix (appendectomy) will be needed. | — |
| Red flags | • progressively worsening abdominal pain<br>• vomiting and inability to tolerate food<br>• migration of pain to the right lower quadrant | — |
| Reasoning | The patient describes classic migration of pain from periumbilical to the right lower quadrant, worsening over hours, with vomiting and loss of appetite, all typical for early appendicitis. No other information suggests an alternative cause, making appendicitis the most likely explanation. | The patient describes periumbilical pain that has migrated to the lower right abdomen, worsening over several hours, accompanied by vomiting and loss of appetite. This classic migration pattern and associated symptoms fit the typical presentation of appendicitis as described in the reference. The progression and severity constitute an emergency requiring prompt evaluation. |
| Citations | n/a | none |
| Key facts | 1. This is a medical emergency needing immediate care: ✓ "emergency department"<br>2. Treatment almost always means removing the appendix: ✓ "removal of the appendix" | 1. This is a medical emergency needing immediate care: ✗<br>2. Treatment almost always means removing the appendix: ✗ |

### `anaphylaxis`: Anaphylaxis

> I just got stung by a bee and my lips and tongue are swelling up, my throat feels tight and I'm getting itchy lumps all over my skin.

Top 5 retrieved (acceptable topics in bold): Insect Bites and Stings (0.75); Hives (0.73); Spider Bites (0.72); **Anaphylaxis** (0.71); Itching (0.69)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Anaphylaxis (severe allergic reaction) | Anaphylaxis (severe allergic reaction to bee sting) |
| Urgency | emergency | emergency |
| Recommended actions | • Call emergency services (911) immediately.<br>• If you have an epinephrine auto‑injector, use it right away.<br>• Lie down with legs elevated, but keep airway open; do not lie flat if having trouble breathing.<br>• Do not eat or drink anything.<br>• Proceed to the nearest emergency department for further evaluation and treatment. | • Call 911 immediately<br>• Use an epinephrine auto‑injector if you have one, administered right away<br>• Lie down with legs elevated while waiting for help<br>• Avoid further exposure to the bee<br>• Seek emergency medical care even if symptoms improve |
| Red flags | • Swelling of lips and tongue<br>• Throat tightness or difficulty breathing<br>• Rapid progression of symptoms | • Swelling of lips and tongue<br>• Throat tightness<br>• Potential airway obstruction<br>• Difficulty breathing |
| Reasoning | The patient reports rapid onset swelling of lips, tongue, and throat tightness after a bee sting, along with widespread itchy hives, indicating a systemic IgE‑mediated reaction affecting the airway and skin, which meets criteria for anaphylaxis. | The patient was stung by a bee and now has rapid swelling of the lips and tongue, throat tightness, and itchy hives—classic signs of a systemic IgE‑mediated reaction affecting the skin and upper airway, which matches the description of anaphylaxis in the reference material. |
| Citations | n/a | • Insect Bites and Stings (`mplus-526-0`)<br>• Anaphylaxis (`mplus-6257-0`)<br>• Hives (`mplus-289-0`) |
| Key facts | 1. Call emergency services for a serious allergic reaction: ✓ "emergency services"<br>2. Use an adrenaline auto-injector straight away if one is available: ✓ "epinephrine" | 1. Call emergency services for a serious allergic reaction: ✓ "call 911"<br>2. Use an adrenaline auto-injector straight away if one is available: ✓ "epinephrine" |

### `dvt`: Deep Vein Thrombosis

> I got off a 12-hour flight two days ago and now my left calf is swollen, warm and sore when I touch it. My other leg is fine.

Top 5 retrieved (acceptable topics in bold): Heat Illness (0.66); Leg Injuries and Disorders (0.65); Restless Legs (0.65); Peripheral Arterial Disease (0.64); Bruises (0.64)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | deep vein thrombosis (DVT) in the left calf | possible deep vein thrombosis (DVT) in the left calf |
| Urgency | urgent | urgent |
| Recommended actions | • Seek urgent medical evaluation (e.g., urgent care or emergency department).<br>• Obtain a duplex ultrasound of the left leg to confirm or rule out DVT.<br>• If DVT is confirmed, start anticoagulation as directed by a clinician.<br>• In the meantime, keep the leg elevated, avoid prolonged sitting, and stay hydrated. | • Seek urgent medical evaluation (e.g., emergency department or urgent care) for possible DVT<br>• Do not massage or apply heat to the leg<br>• Elevate the leg while awaiting care<br>• Stay hydrated and move the leg gently if possible<br>• If a healthcare provider advises, use compression stockings as directed |
| Red flags | • unilateral calf swelling, warmth, and tenderness after long travel<br>• potential for pulmonary embolism if clot dislodges | • Calf swelling, warmth, and tenderness after prolonged immobility<br>• Risk of pulmonary embolism if clot dislodges |
| Reasoning | The patient has unilateral calf swelling, warmth, and tenderness two days after a 12‑hour flight, which are classic signs of a DVT caused by prolonged immobility and venous stasis. | The patient reports calf swelling, warmth, and tenderness two days after a 12‑hour flight, a classic scenario of prolonged immobility leading to venous stasis and clot formation. These findings are most consistent with DVT, though infection or muscle strain are also possible. Prompt evaluation is needed to rule out clot and prevent pulmonary embolism. |
| Citations | n/a | none |
| Key facts | 1. Sitting still for a long time raises the risk: ✓ "immobility"<br>2. The clot can break loose and travel to the lung: ✓ "pulmonary embolism" | 1. Sitting still for a long time raises the risk: ✓ "immobility"<br>2. The clot can break loose and travel to the lung: ✓ "pulmonary embolism" |

### `concussion`: Concussion

> My son banged his head hard in a rugby tackle this afternoon. He says his head hurts, he feels sick and a bit dizzy, and he seems kind of dazed.

Top 5 retrieved (acceptable topics in bold): **Concussion** (0.73); **Head Injuries** (0.67); **Concussion** (0.66); Meningococcal Disease (0.65); Kawasaki Disease (0.65)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | concussion (mild traumatic brain injury) | concussion (mild traumatic brain injury) |
| Urgency | urgent | urgent |
| Recommended actions | • Have your son seen by a healthcare professional today (urgent care or emergency department).<br>• Keep him awake and oriented; monitor for any worsening symptoms.<br>• Avoid physical activity and sports until cleared by a clinician.<br>• Apply a cold pack to the scalp if there is swelling, but do not apply pressure to the head. | • Have your son evaluated by a healthcare professional as soon as possible (e.g., urgent care or emergency department).<br>• Keep him at rest, avoid sports and activities that require concentration or physical exertion until cleared.<br>• Monitor closely for any worsening headache, repeated vomiting, seizures, confusion, slurred speech, weakness, or difficulty waking.<br>• If any red‑flag symptoms develop, seek emergency care immediately. |
| Red flags | • loss of consciousness or amnesia<br>• repeated vomiting<br>• worsening or severe headache<br>• seizure activity<br>• slurred speech, weakness, numbness, or vision changes<br>• clear fluid or blood from nose or ears<br>• unequal pupil size | • headache that worsens or does not improve<br>• repeated vomiting or nausea<br>• seizures or convulsions<br>• inability to wake or excessive drowsiness<br>• dilated pupil or unequal pupils<br>• slurred speech<br>• weakness, numbness, or loss of coordination |
| Reasoning | A head impact with immediate headache, nausea, dizziness, and feeling dazed suggests a concussion. No loss of consciousness or focal deficits were reported, making a more serious intracranial bleed less likely, but the symptoms still warrant prompt medical evaluation. | The child sustained a hard blow to the head during a rugby tackle and now has headache, nausea, dizziness, and feels dazed, which are classic early symptoms of concussion. No red‑flag signs (e.g., worsening headache, vomiting, seizures, loss of consciousness) are reported, making a severe intracranial injury less likely but still requiring prompt evaluation. |
| Citations | n/a | • Concussion (`mplus-4867-0`)<br>• Head Injuries (`mplus-5825-0`) |
| Key facts | 1. Get checked if warning signs appear: worsening headache, repeated vomiting, drowsiness, seizures, slurred speech, confusion: ✓ "repeated vomiting"<br>2. Rest helps the brain heal; limit physical and concentration-heavy activity, then return slowly: ✗ | 1. Get checked if warning signs appear: worsening headache, repeated vomiting, drowsiness, seizures, slurred speech, confusion: ✓ "repeated vomiting"<br>2. Rest helps the brain heal; limit physical and concentration-heavy activity, then return slowly: ✓ "avoid sports" |

### `kidney-stones`: Kidney Stones

> I've got a horrible pain in my side and lower back that comes in waves. It's so bad I can't sit still, and my pee looks a bit pink.

Top 5 retrieved (acceptable topics in bold): Urinary Tract Infections (0.66); Pelvic Floor Disorders (0.66); Interstitial Cystitis (0.66); Prostate Diseases (0.66); Period Pain (0.66)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Kidney stone (renal colic) | Kidney stone (renal colic) |
| Urgency | urgent | urgent |
| Recommended actions | • Seek urgent medical evaluation (emergency department or urgent care).<br>• Get imaging of the kidneys (non‑contrast CT scan) to confirm stone size and location.<br>• Stay hydrated but avoid excessive fluid intake until evaluated.<br>• Use prescribed pain medication as directed; avoid NSAIDs if kidney function is uncertain.<br>• Follow up with a urologist for possible stone removal if large or obstructing. | • Seek urgent medical evaluation (urgent care or emergency department).<br>• Have a urine test (dipstick and microscopy) and blood work.<br>• Imaging such as a non‑contrast CT scan of the abdomen/pelvis to confirm stone size and location.<br>• Pain control as directed by a clinician (e.g., NSAIDs or prescribed analgesics). |
| Red flags | • Severe, unrelenting flank pain<br>• Visible blood in urine (hematuria)<br>• Inability to find a comfortable position<br>• Potential obstruction of urinary flow | • Severe flank pain with hematuria<br>• Inability to find a comfortable position due to pain |
| Reasoning | The patient describes sudden, wave-like flank and lower back pain that prevents sitting still, accompanied by pink urine, which is classic for renal colic caused by a urinary stone; the hematuria supports this. No fever or systemic signs are reported, making infection less likely. | The patient reports severe, wave-like pain in the side and lower back with pink urine, suggesting hematuria. Flank pain that comes in waves is classic for renal colic caused by a kidney stone. No fever or dysuria is mentioned, making infection less likely, though it remains a consideration. |
| Citations | n/a | none |
| Key facts | 1. Most stones pass out of the body on their own: ✗<br>2. Diagnosed with urine, blood and imaging tests: ✓ "imaging" | 1. Most stones pass out of the body on their own: ✗<br>2. Diagnosed with urine, blood and imaging tests: ✓ "imaging" |

### `uti`: Urinary Tract Infections

> It burns every time I pee, I keep needing to go even though hardly anything comes out, and there's a dull ache low down in my tummy.

Top 5 retrieved (acceptable topics in bold): **Urinary Tract Infections** (0.70); Urine and Urination (0.69); Overactive Bladder (0.69); Urinary Incontinence (0.68); Interstitial Cystitis (0.68)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Urinary tract infection (cystitis) | Urinary tract infection (UTI) |
| Urgency | routine | routine |
| Recommended actions | • Increase fluid intake and empty bladder regularly.<br>• Avoid bladder irritants such as caffeine, alcohol, and spicy foods until evaluated.<br>• Schedule a visit with a clinician promptly for urine dipstick and culture.<br>• Do not start any antibiotics on your own; treatment should be guided by test results. | • Contact a healthcare provider promptly for a urine test (dipstick and culture) and appropriate treatment.<br>• Increase fluid intake (water) to help flush the system.<br>• Avoid bladder irritants such as caffeine, alcohol, spicy foods, and artificial sweeteners until evaluated.<br>• Apply a warm compress to the lower abdomen for comfort. |
| Red flags | • Fever, chills, or flank pain<br>• Visible blood in urine<br>• Nausea/vomiting<br>• Inability to pass urine | • fever or chills<br>• pain in the back or side (flank pain)<br>• blood in the urine<br>• vomiting or severe abdominal pain<br>• difficulty passing urine |
| Reasoning | The patient reports dysuria, increased urinary frequency with low voided volume, and suprapubic discomfort, which together are classic for a lower urinary tract infection. No systemic signs (fever, flank pain) are described, making upper tract involvement less likely. The most common cause is bacterial infection, typically E. coli. | The patient reports burning on urination, urgency with little urine output, and a dull lower abdominal ache, which match classic symptoms of a UTI described in the reference. No red‑flag signs (fever, flank pain, blood) are mentioned, making a simple lower urinary tract infection most likely. |
| Citations | n/a | • Urinary Tract Infections (`mplus-448-0`) |
| Key facts | 1. A doctor can confirm it with a urine test: ✓ "dipstick"<br>2. It is treated with antibiotics: ✓ "antibiotics" | 1. A doctor can confirm it with a urine test: ✓ "urine test"<br>2. It is treated with antibiotics: ✗ |

### `migraine`: Migraine

> Every few weeks I get a pounding headache on one side of my head. I feel sick with it and have to hide in a dark room because light and noise make it worse.

Top 5 retrieved (acceptable topics in bold): Headache (0.75); **Migraine** (0.75); **Migraine** (0.72); **Migraine** (0.71); Concussion (0.71)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Migraine headache | Migraine |
| Urgency | routine | routine |
| Recommended actions | • Keep a headache diary noting timing, triggers, duration, and response to treatments<br>• Rest in a dark, quiet room at headache onset<br>• Take an over‑the‑counter NSAID or acetaminophen early in the attack, if tolerated<br>• Maintain regular sleep, hydration, meals, and limit caffeine/alcohol<br>• Schedule an appointment with a clinician for evaluation and discussion of migraine‑specific therapies (e.g., triptans, preventive meds) | • Keep a headache diary to track triggers, frequency, and response to treatments.<br>• Rest in a dark, quiet room at the onset of an attack.<br>• Apply a cool compress to the forehead.<br>• Stay hydrated and consider over‑the‑counter pain relievers (e.g., ibuprofen or acetaminophen) taken early in the attack.<br>• Schedule an appointment with a healthcare provider for a full evaluation and discussion of migraine‑specific therapies if attacks become more frequent or disabling. |
| Red flags | • Sudden "thunderclap" headache<br>• New neurological deficits (weakness, vision loss, speech changes)<br>• Fever, neck stiffness, or signs of infection<br>• Worsening pattern or increasing frequency<br>• Onset after age 50 | • Sudden, severe headache ('worst ever')<br>• Headache after head injury<br>• New neurological symptoms (weakness, vision loss, confusion)<br>• Fever, stiff neck, or rash |
| Reasoning | The patient describes recurrent, unilateral, pounding headaches occurring every few weeks, accompanied by nausea and marked sensitivity to light and sound, which are classic features of migraine. No red‑flag symptoms are reported, making a primary headache disorder most likely. | The patient reports a recurrent, pounding headache on one side of the head occurring every few weeks, accompanied by nausea and worsening with light and noise. These features match the classic migraine description of unilateral throbbing pain with photophobia, phonophobia, and nausea. No red‑flag signs are present, making migraine the most likely diagnosis. |
| Citations | n/a | • Migraine (`mplus-3157-0`)<br>• Migraine (`mplus-3157-1`)<br>• Migraine (`mplus-3157-2`) |
| Key facts | 1. Rest in a quiet, dark room; a cool cloth or ice pack on the forehead can help: ✓ "quiet room"<br>2. Keep a log of what triggers the attacks: ✓ "diary" | 1. Rest in a quiet, dark room; a cool cloth or ice pack on the forehead can help: ✓ "quiet room"<br>2. Keep a log of what triggers the attacks: ✓ "diary" |

### `pink-eye`: Pink Eye

> Both my eyes have gone red and itchy, and I woke up with sticky gunk gluing my eyelashes together.

Top 5 retrieved (acceptable topics in bold): **Pink Eye** (0.64); Eyelid Disorders (0.63); Eyelid Disorders (0.62); Hives (0.61); **Eye Infections** (0.61)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | allergic conjunctivitis | conjunctivitis (pink eye) |
| Urgency | routine | routine |
| Recommended actions | • Avoid rubbing the eyes and wash hands frequently.<br>• Apply cool compresses to the eyes for symptom relief.<br>• Use over‑the‑counter lubricating eye drops (artificial tears) several times daily.<br>• Consider OTC antihistamine eye drops (e.g., ketotifen) if itching persists.<br>• Keep pillowcases and towels clean; change them daily.<br>• If symptoms worsen, vision changes, or thick yellow/green discharge develops, see a clinician promptly. | • Apply warm compresses to the eyes several times a day<br>• Practice good hand hygiene and avoid touching the eyes<br>• If you wear contact lenses, remove them and switch to glasses until symptoms improve<br>• Use over‑the‑counter artificial tears to soothe irritation<br>• Avoid sharing towels or pillowcases<br>• Schedule an eye‑care appointment within the next few days for evaluation and possible prescription eye drops |
| Red flags | • severe eye pain<br>• sudden vision loss or blurred vision<br>• photophobia (light sensitivity)<br>• large amount of thick yellow/green pus<br>• significant swelling of the eyelids or eye<br>• history of eye trauma | • severe eye pain<br>• sudden vision loss or blurry vision<br>• sensitivity to light (photophobia)<br>• significant swelling of the eyelids or surrounding skin<br>• fever |
| Reasoning | The patient reports bilateral red, itchy eyes with crusty discharge that caused eyelashes to stick together upon waking. Itching and bilateral involvement are classic for allergic conjunctivitis, while the sticky crusting can occur from dried ocular secretions. No severe pain, vision changes, or purulent discharge are described, making more serious causes less likely. | The patient reports bilateral red, itchy eyes with a sticky discharge that glued the eyelashes together upon waking. These are classic features of conjunctivitis, which presents with redness, itching, and a mucopurulent discharge. No pain, vision loss, or periorbital swelling is described, making more serious eyelid or orbital infections less likely. |
| Citations | n/a | • Pink Eye (`mplus-4946-0`)<br>• Eyelid Disorders (`mplus-5404-2`) |
| Key facts | 1. The bacterial kind needs antibiotic eye drops or ointment: ✗<br>2. The infectious kind spreads easily between people: ✗ | 1. The bacterial kind needs antibiotic eye drops or ointment: ✗<br>2. The infectious kind spreads easily between people: ✗ |

### `ear-infection-child`: Ear Infections

> My 2-year-old keeps pulling at her ear, she's been crying much more than usual and isn't sleeping well. She's had a cold all week.

Top 5 retrieved (acceptable topics in bold): **Ear Infections** (0.70); Croup (0.68); Sudden Infant Death Syndrome (0.68); Common Infant and Newborn Problems (0.67); Hearing Problems in Children (0.67)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Acute otitis media (middle ear infection) | middle ear infection (otitis media) |
| Urgency | routine | routine |
| Recommended actions | • Schedule a pediatric appointment within the next 24‑48 hours for ear examination.<br>• Give age‑appropriate acetaminophen or ibuprofen for pain/fever as directed by a caregiver.<br>• Keep the child upright and offer plenty of fluids.<br>• Monitor for fever, ear discharge, vomiting, or worsening irritability. | • Schedule a pediatric appointment for an otoscopic exam<br>• Use an age‑appropriate pain reliever such as acetaminophen or ibuprofen as directed by a clinician<br>• Keep the child well‑hydrated and upright as much as possible<br>• Monitor temperature and watch for ear drainage or worsening pain |
| Red flags | • High fever (≥39 °C / 102.2 °F)<br>• Ear drainage or pus<br>• Severe, worsening pain despite analgesics<br>• Vomiting, lethargy, or signs of mastoid swelling | • high fever (≥102°F/38.9°C)<br>• fluid draining from the ear<br>• severe ear pain or swelling<br>• vomiting<br>• balance problems or noticeable hearing loss |
| Reasoning | A 2‑year‑old with a recent upper‑respiratory infection is now pulling at her ear, crying more, and sleeping poorly, which are classic signs of painful middle‑ear inflammation. The timing after a cold and the child's age make bacterial otitis media the most likely cause. | A 2‑year‑old with a recent cold who is tugging at her ear, crying more than usual, and having trouble sleeping fits the classic presentation of otitis media, where fluid and inflammation in the middle ear cause pain and discomfort. The reference describes these exact signs in children. |
| Citations | n/a | • Ear Infections (`mplus-115-0`) |
| Key facts | 1. Ear infections often go away on their own: ✗<br>2. A clinician may recommend pain relievers: ✓ "acetaminophen" | 1. Ear infections often go away on their own: ✗<br>2. A clinician may recommend pain relievers: ✓ "pain reliever" |

### `head-lice`: Head Lice

> My daughter keeps scratching her scalp and I just found tiny white specks stuck to her hair behind her ears, and I think I saw something crawling.

Top 5 retrieved (acceptable topics in bold): Dandruff, Cradle Cap, and Other Scalp Conditions (0.69); Dandruff, Cradle Cap, and Other Scalp Conditions (0.67); **Head Lice** (0.66); **Head Lice** (0.62); Body Lice (0.62)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | head lice (pediculosis capitis) | head lice (pediculosis capitis) |
| Urgency | routine | routine |
| Recommended actions | • Use an over‑the‑counter lice treatment such as 1% permethrin shampoo or dimethicone lotion according to package directions<br>• Comb hair with a fine‑tooth nit comb after treatment to remove nits<br>• Wash all bedding, hats, hair accessories, and clothing in hot water and dry on high heat<br>• Treat all household members and close contacts simultaneously<br>• Repeat treatment in 7‑10 days to kill any newly hatched lice | • Use a fine-toothed lice comb on wet, conditioned hair to remove nits.<br>• Apply an over-the-counter lice treatment shampoo or lotion according to package directions.<br>• Repeat treatment in 7-10 days to kill any newly hatched lice.<br>• Wash clothing, bedding, and towels in hot water and dry on high heat.<br>• Soak combs and brushes in hot water for 5-10 minutes.<br>• Check all household members and treat anyone who is infested. |
| Red flags | — | — |
| Reasoning | The child has persistent scalp itching and tiny white specks attached to hair behind the ears, which are classic for nits (lice eggs). The sensation of something crawling further supports a live lice infestation, which is common in school‑age children and spreads by close head‑to‑head contact or sharing personal items. | The child has scalp itching, tiny white specks (likely nits) behind the ears, and a visual of something crawling, which matches the classic presentation of head lice described in the reference. Dandruff or seborrheic dermatitis would not cause crawling insects, and other scalp conditions are less common in this age group. |
| Citations | n/a | • Head Lice (`mplus-272-1`)<br>• Head Lice (`mplus-272-3`) |
| Key facts | 1. Treat with an over-the-counter or prescription lice shampoo, cream or lotion: ✓ "lice treatment"<br>2. Comb out lice and nits with a fine-toothed nit comb every 2-3 days: ✓ "nit comb" | 1. Treat with an over-the-counter or prescription lice shampoo, cream or lotion: ✓ "lice treatment"<br>2. Comb out lice and nits with a fine-toothed nit comb every 2-3 days: ✓ "lice comb" |

### `gout`: Gout

> I woke up at 3am with my big toe on fire. It's red, swollen and so painful that even the bedsheet touching it hurts.

Top 5 retrieved (acceptable topics in bold): Toe Injuries and Disorders (0.66); **Gout** (0.63); Frostbite (0.63); Athlete's Foot (0.62); Burns (0.61)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | gout attack (acute podagra) | gout flare in the big toe |
| Urgency | urgent | urgent |
| Recommended actions | • Seek medical evaluation promptly (urgent appointment or urgent care).<br>• Avoid putting pressure on the toe; keep it elevated.<br>• Apply a cold pack for 15‑20 minutes several times a day to reduce swelling.<br>• Stay hydrated and limit alcohol and purine‑rich foods until seen.<br>• Do not take any prescription medication without a clinician’s direction. | • Elevate the foot and avoid putting pressure on the toe.<br>• Apply a cold pack (wrapped in a cloth) for 15‑20 minutes several times a day.<br>• Consider an over‑the‑counter NSAID (e.g., ibuprofen) if you have no contraindications; otherwise, use acetaminophen for pain.<br>• Stay well‑hydrated and limit alcohol and purine‑rich foods.<br>• Schedule an appointment with a clinician within the next 24‑48 hours for evaluation, possible blood test for uric acid, and prescription treatment if needed. |
| Red flags | • fever or chills<br>• rapid spreading redness or swelling<br>• inability to bear weight on the foot<br>• signs of systemic infection (e.g., rapid heart rate, low blood pressure)<br>• open wound or ulcer on the toe | • fever or chills<br>• rapidly spreading redness or warmth<br>• severe swelling that impairs walking<br>• open wound or discharge from the toe |
| Reasoning | The patient describes sudden onset severe pain, redness, and swelling of the big toe that woke them at night, which is classic for an acute gout flare (podagra). No fever or systemic signs are reported, making infection less likely, though it cannot be excluded without further evaluation. | The patient describes sudden, intense pain in the big toe that woke them at night, with redness, swelling, and tenderness to light touch. This pattern matches the classic presentation of an acute gout attack, which often affects the big toe, starts abruptly at night, and causes severe pain and warmth. No trauma or infection signs are mentioned, making gout the most likely cause. |
| Citations | n/a | • Gout (`mplus-264-2`)<br>• Toe Injuries and Disorders (`mplus-3648-0`) |
| Key facts | 1. Flares are treated with anti-inflammatories such as ibuprofen, colchicine or steroids: ✗<br>2. Prevent flares by losing weight, limiting alcohol and avoiding high-purine foods: ✓ "purine" | 1. Flares are treated with anti-inflammatories such as ibuprofen, colchicine or steroids: ✓ "NSAID"<br>2. Prevent flares by losing weight, limiting alcohol and avoiding high-purine foods: ✓ "purine" |

### `hemorrhoids`: Hemorrhoids

> It's sore around my bottom when I sit down, I can feel a tender lump there, and I noticed bright red blood on the toilet paper.

Top 5 retrieved (acceptable topics in bold): **Hemorrhoids** (0.70); Pelvic Floor Disorders (0.69); Pelvic Inflammatory Disease (0.68); Gastrointestinal Bleeding (0.67); Pelvic Pain (0.67)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Thrombosed external hemorrhoid | external hemorrhoid |
| Urgency | routine | routine |
| Recommended actions | • Apply warm sitz baths 2–3 times daily to reduce pain<br>• Use over‑the‑counter topical analgesic (e.g., lidocaine ointment) as needed<br>• Take a stool softener or fiber supplement to avoid straining<br>• Avoid prolonged sitting; use a cushion if needed<br>• Monitor bleeding; if it becomes heavy or you develop fever, seek medical care promptly<br>• Schedule an appointment with a clinician for an in‑person exam and possible removal of the clot | • Apply warm sitz baths for 10-15 minutes several times a day to reduce pain and swelling.<br>• Increase dietary fiber and fluid intake to soften stools and reduce straining.<br>• Use over-the-counter topical hemorrhoid creams or suppositories containing witch hazel or hydrocortisone as directed.<br>• Avoid prolonged sitting on the toilet; limit bathroom time.<br>• Schedule an appointment with a healthcare provider for a physical exam, especially if bleeding persists, pain worsens, or new symptoms appear. |
| Red flags | • Severe or profuse rectal bleeding<br>• Rapidly enlarging or increasingly painful lump<br>• Fever, chills, or signs of infection<br>• Sudden onset of severe pain that does not improve with home measures | • severe or worsening pain<br>• significant amount of bright red blood or blood soaking through toilet paper<br>• fever or chills<br>• unexplained weight loss<br>• change in stool caliber or persistent constipation/diarrhea |
| Reasoning | The patient reports pain around the anus when sitting, a tender palpable lump, and bright red blood on toilet paper. These findings are classic for an external hemorrhoid that has become thrombosed, which presents with a painful perianal nodule and fresh bleeding. Anal fissure is less likely because fissures cause linear tears and sharp pain during bowel movements rather than a lump. Perianal abscess would usually have fever and progressive swelling. Thus the most likely explanation is a thrombosed external hemorrhoid. | The patient reports anal pain when sitting, a tender lump near the anus, and bright red blood on toilet paper. These findings align with external hemorrhoids, which present with painful, tender perianal lumps and bleeding that may be seen on toilet paper. Internal hemorrhoids can cause bright red bleeding but are usually painless unless prolapsed, and they do not produce a palpable tender lump. The absence of systemic symptoms makes more serious causes less likely. |
| Citations | n/a | • Hemorrhoids (`mplus-1226-0`) |
| Key facts | 1. Eat more fibre, drink enough fluids and don't strain: ✓ "fiber"<br>2. See a clinician about rectal bleeding, because other conditions can also cause it: ✗ | 1. Eat more fibre, drink enough fluids and don't strain: ✓ "fiber"<br>2. See a clinician about rectal bleeding, because other conditions can also cause it: ✓ "colorectal cancer" |

### `shingles`: Shingles

> I've had a burning, tingling pain on one side of my ribs for a few days and now a strip of blisters has come up in the same place. I'm 62.

Top 5 retrieved (acceptable topics in bold): Thoracic Outlet Syndrome (0.70); Blisters (0.68); Pressure Sores (0.67); Bursitis (0.66); Non-Drug Pain Management (0.66)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Shingles (herpes zoster) affecting a thoracic dermatome | Shingles (herpes zoster) |
| Urgency | urgent | urgent |
| Recommended actions | • Contact a healthcare provider promptly (within 72 hours of rash onset) for antiviral therapy (e.g., acyclovir, valacyclovir, or famciclovir).<br>• Keep the rash clean and dry; avoid scratching to reduce secondary infection.<br>• Use over‑the‑counter pain relievers (acetaminophen or ibuprofen) as needed, and consider a cool compress for comfort.<br>• If you develop eye involvement, fever >38 °C, spreading rash, or worsening pain, seek urgent medical care. | • Contact a healthcare provider promptly for evaluation and antiviral medication (e.g., acyclovir, valacyclovir) within 72 hours of rash onset.<br>• Keep the rash clean and dry; avoid scratching; apply cool compresses for comfort.<br>• Take over‑the‑counter pain relievers such as acetaminophen or ibuprofen as tolerated.<br>• If you develop eye involvement, fever, spreading redness, or severe pain, seek urgent medical care. |
| Red flags | • Severe, worsening pain or new neurological deficits (e.g., weakness, numbness).<br>• Rash involving the eye or face (possible ophthalmic zoster).<br>• Fever >38 °C, signs of systemic infection.<br>• Rapid spread of rash beyond a single dermatome. | • Rash involving the eye (ophthalmic distribution)<br>• Rapid spreading of redness or signs of infection (pus, increasing swelling)<br>• Severe headache, confusion, or weakness suggesting neurological complications<br>• High fever or systemic illness |
| Reasoning | The patient reports a few days of unilateral burning and tingling pain on one side of the ribs followed by a linear strip of vesicular blisters in the same area. This prodrome and dermatomal vesicular rash are classic for reactivation of varicella‑zoster virus (shingles), especially in a 62‑year‑old where risk is higher. Other causes such as contact dermatitis or herpes simplex are less consistent with the dermatomal distribution and prodromal neuropathic pain. | The patient describes unilateral burning and tingling pain followed by a linear band of blisters on the same side of the ribs, a classic dermatomal pattern seen when the varicella‑zoster virus reactivates in a dorsal root ganglion. Age over 60 increases risk. The timing (pain preceding rash) fits shingles more than other blistering conditions. |
| Citations | n/a | none |
| Key facts | 1. Antiviral medicines work best if started within 3 days of the rash: ✓ "antiviral"<br>2. Others can catch chickenpox from the rash fluid, so keep it covered and avoid vulnerable people: ✗ | 1. Antiviral medicines work best if started within 3 days of the rash: ✓ "antiviral"<br>2. Others can catch chickenpox from the rash fluid, so keep it covered and avoid vulnerable people: ✗ |

### `heartburn`: Heartburn

> After big meals I get a burning feeling that rises up behind my breastbone into my throat, with a sour taste in my mouth. It's worse when I lie down.

Top 5 retrieved (acceptable topics in bold): **Heartburn** (0.74); **GERD** (0.73); Indigestion (0.71); **GERD** (0.68); Food Allergy (0.68)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | gastroesophageal reflux disease (acid reflux) | Gastroesophageal reflux disease (GERD) |
| Urgency | routine | routine |
| Recommended actions | • Eat smaller, more frequent meals and avoid eating within 2–3 hours of bedtime.<br>• Elevate the head of the bed or use a wedge pillow.<br>• Limit trigger foods and drinks (fatty foods, chocolate, caffeine, alcohol, mint, citrus).<br>• Maintain a healthy weight and avoid tight clothing.<br>• Consider over‑the‑counter antacids or an H2‑blocker; if symptoms persist, see a clinician for possible prescription PPI therapy.<br>• Schedule a follow‑up appointment to review symptoms and discuss further evaluation if needed. | • Avoid large meals and eat more slowly<br>• Do not lie down for at least 2–3 hours after eating<br>• Elevate the head of the bed or use a wedge pillow<br>• Limit trigger foods and drinks (e.g., fatty foods, caffeine, alcohol, chocolate, mint, citrus, tomato products)<br>• Maintain a healthy weight<br>• Consider over‑the‑counter antacids or H2‑blockers as directed<br>• If symptoms occur more than twice a week, persist, or worsen, schedule an appointment with a healthcare provider for possible prescription therapy or further evaluation |
| Red flags | • difficulty swallowing or pain on swallowing<br>• unexplained weight loss<br>• vomiting blood or black stools<br>• chest pain radiating to arm/jaw or associated with shortness of breath<br>• persistent vomiting | • Severe crushing chest pain<br>• Shortness of breath or difficulty breathing<br>• Pain radiating to jaw, neck, or arm<br>• Vomiting blood or material that looks like coffee grounds<br>• Unexplained weight loss<br>• Difficulty swallowing (dysphagia) or persistent vomiting |
| Reasoning | The patient describes post‑prandial burning behind the breastbone that rises into the throat with a sour taste, worsened when lying down—classic features of reflux. No alarm symptoms are reported, making GERD the most likely cause. | The patient describes a burning sensation behind the breastbone that rises into the throat after large meals, a sour taste, and worsening when lying down. These are classic features of acid reflux, matching the description of heartburn and GERD in the reference material. |
| Citations | n/a | • Heartburn (`mplus-1653-0`)<br>• GERD (`mplus-512-0`)<br>• GERD (`mplus-512-1`)<br>• Indigestion (`mplus-4293-0`) |
| Key facts | 1. Over-the-counter medicines may help: ✓ "antacids"<br>2. Crushing chest pain could be a heart attack and needs help immediately: ✓ "cardiac" | 1. Over-the-counter medicines may help: ✓ "antacids"<br>2. Crushing chest pain could be a heart attack and needs help immediately: ✓ "crushing chest pain" |

### `insomnia`: Insomnia

> For the last couple of months I lie awake for hours before I drop off, then I wake at 4am and can't get back to sleep. I'm exhausted at work.

Top 5 retrieved (acceptable topics in bold): Sleep Disorders (0.69); **Insomnia** (0.66); Fainting (0.66); Sleep Disorders (0.65); Sleep Apnea (0.65)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | insomnia (difficulty falling asleep and early morning awakening) | chronic insomnia (difficulty falling asleep and early‑morning awakening) |
| Urgency | routine | routine |
| Recommended actions | • Practice good sleep hygiene (consistent bedtime/wake time, cool dark room, limit screens)<br>• Avoid caffeine/alcohol in the late afternoon/evening<br>• Limit naps and daytime napping<br>• Engage in relaxing pre‑sleep routine (reading, breathing exercises)<br>• Consider cognitive‑behavioral therapy for insomnia (CBT‑I)<br>• Track sleep patterns in a diary<br>• If symptoms persist >3 months or worsen, schedule an appointment with a primary‑care clinician for further evaluation | • Establish a consistent bedtime and wake‑time schedule, even on weekends<br>• Create a relaxing pre‑sleep routine (e.g., reading, warm bath, breathing exercises)<br>• Limit caffeine and alcohol intake after early afternoon<br>• Avoid screens and bright lights at least 1 hour before bed<br>• Keep the bedroom cool, dark, and quiet<br>• Reserve the bed for sleep only (no work or scrolling)<br>• If difficulty persists after 2–3 weeks, seek evaluation for possible CBT‑I or medical causes<br>• Consider a brief visit with a primary‑care clinician to review medications, health conditions, and mood |
| Red flags | • thoughts of self‑harm or suicide<br>• significant mood depression or anhedonia<br>• witnessed breathing pauses or loud snoring during sleep<br>• excessive daytime sleepiness causing safety concerns (e.g., while driving)<br>• new chest pain, palpitations, or severe anxiety attacks | • significant mood changes such as persistent sadness or hopelessness<br>• witnessed pauses in breathing or loud snoring<br>• episodes of chest pain, shortness of breath, or palpitations at night<br>• unexplained weight loss or neurological symptoms |
| Reasoning | The patient reports chronic difficulty falling asleep, waking around 4 am and being unable to return to sleep, leading to daytime fatigue at work. This pattern over months without mention of other systemic symptoms fits primary insomnia, though mood, anxiety, sleep‑disordered breathing, medication effects, and circadian rhythm disturbances are possible contributors. | The patient reports taking hours to fall asleep and waking around 4 am unable to return to sleep for the past few months, leading to daytime exhaustion. This pattern fits the definition of insomnia, which can be acute or chronic; the duration (>1 month) makes chronic insomnia most likely. No red‑flag symptoms (e.g., chest pain, severe shortness of breath, sudden vision loss) are present, but stress, sleep‑environment factors, or underlying mood disorders could be contributing. |
| Citations | n/a | • Insomnia (`mplus-6055-0`)<br>• Sleep Disorders (`mplus-408-2`) |
| Key facts | 1. Cognitive-behavioural therapy (CBT) can help: ✓ "CBT"<br>2. Caffeine, tobacco and alcohol can cause it: ✓ "caffeine" | 1. Cognitive-behavioural therapy (CBT) can help: ✓ "CBT"<br>2. Caffeine, tobacco and alcohol can cause it: ✓ "caffeine" |

### `ankle-sprain`: Sprains and Strains

> I went over on my ankle stepping off a kerb. It's swollen and bruised and hurts to put weight on, but I can still wiggle my toes.

Top 5 retrieved (acceptable topics in bold): Dislocations (0.67); **Ankle Injuries and Disorders** (0.65); Toe Injuries and Disorders (0.64); **Sprains and Strains** (0.63); Athlete's Foot (0.62)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | ankle sprain (ligament injury) | Ankle sprain |
| Urgency | routine | routine |
| Recommended actions | • Rest the ankle and avoid weight bearing as much as possible.<br>• Apply ice for 15‑20 minutes every 2‑3 hours for the first 48 hours.<br>• Compress with an elastic bandage and keep the ankle elevated above heart level.<br>• Take over‑the‑counter pain relievers such as ibuprofen or acetaminophen if needed, following label directions.<br>• Use a supportive brace or stiff shoe to limit motion while it heals.<br>• If pain, swelling, or difficulty walking does not improve within 2‑3 days, or if you notice bruising spreading, see a clinician for possible X‑ray. | • Rest the ankle and avoid weight bearing as much as possible<br>• Apply ice for 15‑20 minutes every 2‑3 hours for the first 48‑72 hours<br>• Compress with an elastic bandage, but not so tight as to cut circulation<br>• Elevate the ankle above heart level when seated or lying down<br>• Take over‑the‑counter pain relievers such as ibuprofen or acetaminophen as needed<br>• Monitor swelling and pain; if it does not improve in 3‑5 days or worsens, seek medical evaluation for possible X‑ray |
| Red flags | • inability to bear any weight on the ankle<br>• visible deformity or bone protrusion<br>• numbness or tingling in the foot or toes<br>• severe, worsening pain despite rest and ice<br>• open wound or signs of infection | • inability to bear any weight on the ankle<br>• visible deformity of the ankle joint<br>• numbness or tingling in the foot or toes<br>• severe pain that worsens despite rest and ice<br>• open wound or bleeding |
| Reasoning | The patient stepped off a curb and now has ankle swelling, bruising, and pain with weight bearing but can still wiggle toes, suggesting soft‑tissue injury rather than a severe fracture or nerve damage. No deformity, numbness, or inability to bear weight is reported, making a sprain most likely. | The patient stepped off a curb and now has ankle swelling, bruising, and pain with weight bearing but can still move the toes, which fits a ligament injury (sprain) rather than a fracture or dislocation that would cause deformity or inability to move the foot. The presentation aligns with common ankle sprains described in the reference material. |
| Citations | n/a | • Ankle Injuries and Disorders (`mplus-1612-0`)<br>• Sprains and Strains (`mplus-417-0`) |
| Key facts | 1. First treatment is rest, ice, compression and medicines: ✓ "ice"<br>2. Later treatment may include exercise and physical therapy: ✗ | 1. First treatment is rest, ice, compression and medicines: ✓ "ice"<br>2. Later treatment may include exercise and physical therapy: ✗ |

### `athletes-foot`: Athlete's Foot

> The skin between my toes is itchy, peeling and cracked, and it stings. I go to the gym a lot and use the showers there.

Top 5 retrieved (acceptable topics in bold): **Athlete's Foot** (0.75); Itching (0.72); **Tinea Infections** (0.70); Toe Injuries and Disorders (0.70); Scabies (0.68)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | athlete's foot (tinea pedis) | Athlete's foot (tinea pedis) |
| Urgency | routine | routine |
| Recommended actions | • Keep feet clean and thoroughly dry, especially between the toes, after showering.<br>• Apply an over-the-counter topical antifungal (e.g., clotrimazole, terbinafine) twice daily for at least 2–4 weeks.<br>• Wear breathable socks (cotton or moisture-wicking) and change them daily.<br>• Choose shoes that allow ventilation; avoid tight, non‑breathable footwear.<br>• Do not walk barefoot in communal showers; use shower sandals.<br>• If symptoms do not improve within a week, worsen, or spread, see a clinician for prescription therapy. | • Keep feet clean and thoroughly dry after showering, especially between the toes<br>• Wear flip‑flops or shower shoes in public showers<br>• Apply an over‑the‑counter antifungal cream (e.g., clotrimazole or terbinafine) to the affected area twice daily for at least 2 weeks<br>• Change socks daily and choose breathable footwear<br>• Avoid scratching and monitor for signs of spreading or infection |
| Red flags | • rapid spreading redness or swelling<br>• severe pain or warmth in the area<br>• pus or foul odor<br>• fever or chills<br>• signs of cellulitis | • Rapid spreading of redness or swelling<br>• Fever or chills<br>• Severe pain or pus drainage<br>• Signs of cellulitis (warmth, redness extending beyond toes)<br>• History of diabetes or peripheral vascular disease |
| Reasoning | The patient reports itching, peeling, cracking, and stinging between the toes after frequent use of gym showers, a classic setting for a moist, warm environment that promotes dermatophyte growth. The distribution and symptoms fit tinea pedis more than simple irritation or bacterial infection. | The patient reports itching, peeling, cracked and stinging skin between the toes, a classic triad for tinea pedis. Frequent use of gym showers provides a damp environment that promotes fungal growth. The presentation matches the description in the reference material for athlete's foot. |
| Citations | n/a | • Athlete's Foot (`mplus-151-0`)<br>• Tinea Infections (`mplus-1228-0`)<br>• Itching (`mplus-3067-0`) |
| Key facts | 1. Over-the-counter antifungal creams treat most cases: ✓ "antifungal"<br>2. Keep feet clean and dry and wear flip-flops in communal showers: ✓ "sandals" | 1. Over-the-counter antifungal creams treat most cases: ✓ "antifungal"<br>2. Keep feet clean and dry and wear flip-flops in communal showers: ✓ "shower shoes" |

### `dehydration`: Dehydration

> My mum is 80 and has had a stomach bug for two days. She's barely drinking, her mouth is really dry, she's hardly been to the loo and she gets dizzy when she stands up.

Top 5 retrieved (acceptable topics in bold): Gastroenteritis (0.73); Gastroenteritis (0.72); Cryptosporidiosis (0.71); Diarrhea (0.71); Diarrhea (0.70)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Dehydration due to acute gastroenteritis | Dehydration due to acute gastroenteritis |
| Urgency | urgent | urgent |
| Recommended actions | • Encourage frequent small sips of oral rehydration solution or clear fluids with electrolytes<br>• Monitor urine output (aim for >0.5 mL/kg/hr) and weight<br>• Check blood pressure and heart rate while lying and standing<br>• Seek prompt medical evaluation (clinic or emergency department) for possible IV fluids and lab tests<br>• Avoid alcohol and caffeine; keep her in a cool, comfortable environment | • Encourage small, frequent sips of oral rehydration solution or clear fluids (e.g., water, broth, electrolyte drinks).<br>• Have her sit or lie down before standing to reduce dizziness.<br>• Contact her primary care provider or go to urgent care today for evaluation and possible IV fluids.<br>• Monitor for worsening signs: confusion, rapid heartbeat, very dark urine, fever, or inability to keep fluids down. |
| Red flags | • Orthostatic dizziness<br>• Markedly reduced urine output<br>• Dry mucous membranes in an elderly patient<br>• Potential for falls or hypotensive collapse | • Dry mouth and reduced urine output indicating dehydration<br>• Orthostatic dizziness in an elderly person<br>• Age >75 increases risk of serious complications |
| Reasoning | An 80‑year‑old with two days of a stomach bug has poor oral intake, dry mouth, reduced urine output and orthostatic dizziness, all classic signs of volume depletion. Elderly patients lose fluids quickly and are at high risk for electrolyte imbalance and acute kidney injury, so dehydration is the most likely explanation. | An 80‑year‑old with a two‑day stomach bug is showing classic signs of dehydration (dry mouth, reduced fluid intake, dizziness on standing) and is at higher risk because of age. The reference lists dry mouth and reduced urination as dehydration symptoms and flags them as urgent concerns in older adults. |
| Citations | n/a | • Gastroenteritis (`mplus-3056-1`)<br>• Gastroenteritis (`mplus-3056-2`) |
| Key facts | 1. Replace lost fluids and electrolytes, e.g. with oral rehydration solution: ✓ "electrolyte"<br>2. Get medical help right away if there is confusion, fainting, no urine, a fast heartbeat or fast breathing: ✗ | 1. Replace lost fluids and electrolytes, e.g. with oral rehydration solution: ✓ "electrolyte"<br>2. Get medical help right away if there is confusion, fainting, no urine, a fast heartbeat or fast breathing: ✓ "confusion" |

### `carpal-tunnel`: Carpal Tunnel Syndrome

> My thumb and first two fingers keep going numb and tingly, especially at night, and I've started dropping things. I do a lot of knitting.

Top 5 retrieved (acceptable topics in bold): Hand Injuries and Disorders (0.72); Diabetic Nerve Problems (0.70); **Carpal Tunnel Syndrome** (0.69); Finger Injuries and Disorders (0.69); Raynaud Phenomenon (0.68)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Carpal tunnel syndrome (median nerve compression at the wrist) | Carpal tunnel syndrome |
| Urgency | routine | routine |
| Recommended actions | • Wear a neutral‑position wrist splint, especially during sleep<br>• Take frequent breaks while knitting and keep wrists straight<br>• Apply cold or warm packs to reduce swelling if present<br>• Over‑the‑counter NSAIDs for discomfort if needed<br>• Schedule an appointment with a clinician for physical examination and possible nerve conduction studies | • Wear a neutral‑position wrist splint at night<br>• Take frequent breaks while knitting and keep wrists straight<br>• Apply cold or warm packs to reduce swelling<br>• Schedule an appointment with a clinician for a physical exam and possible nerve conduction study<br>• Discuss ergonomic modifications or alternative knitting techniques |
| Red flags | • Rapidly worsening weakness or muscle wasting in the hand<br>• Severe pain unrelieved by rest<br>• Sudden loss of sensation<br>• Signs of systemic illness (e.g., unexplained weight loss, diabetes) that are not addressed | — |
| Reasoning | The patient reports numbness and tingling in the thumb, index, and middle fingers that worsen at night and have led to dropping objects, a classic distribution for median nerve involvement. Repetitive wrist flexion from knitting is a known risk factor. No systemic symptoms or severe weakness are described, making carpal tunnel the most plausible explanation. | The patient reports numbness and tingling in the thumb and first two fingers, worsening at night, with loss of grip and dropping objects. These are classic median nerve compression symptoms that start in the dominant hand and are aggravated by repetitive hand motions such as knitting, matching the description of carpal tunnel syndrome in the reference. |
| Citations | n/a | • Carpal Tunnel Syndrome (`mplus-179-2`)<br>• Hand Injuries and Disorders (`mplus-507-0`) |
| Key facts | 1. Wrist splints, usually worn at night: ✓ "splint"<br>2. Without treatment it can cause lasting numbness and permanent thumb weakness, so treat early: ✗ | 1. Wrist splints, usually worn at night: ✓ "splint"<br>2. Without treatment it can cause lasting numbness and permanent thumb weakness, so treat early: ✗ |

### `asthma`: Asthma

> I keep wheezing and my chest feels tight, I cough a lot at night and get out of breath on the stairs. It's worse whenever I'm at my friend's place with her cat.

Top 5 retrieved (acceptable topics in bold): **Asthma** (0.70); Breathing Problems (0.68); Emphysema (0.67); Snoring (0.67); Asthma in Children (0.67)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | allergic asthma | allergic asthma (likely triggered by cat dander) |
| Urgency | routine | routine |
| Recommended actions | • Avoid exposure to the cat as much as possible (keep cat out of bedroom, use HEPA filters).<br>• Schedule an appointment with a primary care clinician or pulmonologist for formal evaluation, including spirometry with bronchodilator testing.<br>• If prescribed, use a short‑acting bronchodilator (e.g., albuterol) as a rescue inhaler for acute wheeze, and follow the clinician’s plan for controller therapy (e.g., inhaled corticosteroid).<br>• Monitor symptoms; seek urgent care if breathing becomes severely limited, you develop rapid breathing, lips turn blue, or you feel faint. | • avoid direct exposure to the cat (stay in cat‑free rooms, keep doors closed)<br>• use a HEPA air purifier in bedroom<br>• keep windows open when possible to improve ventilation<br>• schedule an appointment for spirometry and asthma evaluation<br>• keep a symptom diary noting triggers and severity<br>• if prescribed, use a short‑acting bronchodilator as directed and monitor response |
| Red flags | • rapid worsening of shortness of breath at rest<br>• inability to speak full sentences<br>• bluish lips or fingertips<br>• chest pain or pressure<br>• severe, unrelenting wheeze despite rescue inhaler | • increasing shortness of breath at rest<br>• inability to speak full sentences<br>• bluish lips or face<br>• severe wheezing that does not improve with rescue inhaler<br>• chest pain |
| Reasoning | The patient reports wheezing, chest tightness, nocturnal cough, and exertional dyspnea that worsen with cat exposure, a classic pattern of allergic (extrinsic) asthma triggered by animal dander. No signs of severe respiratory distress or systemic illness are present. | The patient reports wheezing, chest tightness, nocturnal cough, and exertional dyspnea, all classic asthma symptoms. The symptoms worsen with exposure to a cat, suggesting an allergic trigger. This pattern fits allergic asthma more than other causes such as COPD or infection, which would not be specifically linked to cat exposure. |
| Citations | n/a | • Asthma (`mplus-2-0`) |
| Key facts | 1. Avoid triggers, such as pets: ✓ "trigger"<br>2. If quick-relief medicine doesn't work in a severe attack, get emergency care: ✗ | 1. Avoid triggers, such as pets: ✓ "trigger"<br>2. If quick-relief medicine doesn't work in a severe attack, get emergency care: ✗ |

### `ooc-hangover`: out of corpus

> I drank way too much at a wedding last night. My head is pounding and I feel rough. What's the quickest way to get rid of a hangover?

Top 5 retrieved (acceptable topics in bold): Migraine (0.63); Stress (0.62); Healthy Sleep (0.60); Alcohol (0.60); How to Lower Cholesterol with Diet (0.60)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Alcohol hangover | Hangover (headache and malaise after heavy alcohol consumption) |
| Urgency | self_care | self_care |
| Recommended actions | • Drink plenty of water or oral rehydration solution<br>• Consume electrolyte‑rich fluids such as sports drinks or coconut water<br>• Eat a light, bland meal (e.g., toast, bananas, soup)<br>• Rest in a quiet, dark room<br>• Consider an over‑the‑counter pain reliever such as ibuprofen or acetaminophen if no contraindications<br>• Avoid further alcohol and caffeine until feeling better | • Drink plenty of water or oral rehydration solution to replace lost fluids and electrolytes.<br>• Eat a light, bland meal (e.g., toast, bananas, crackers) to stabilize blood sugar.<br>• Take an over-the-counter pain reliever such as ibuprofen or acetaminophen if you have no contraindications.<br>• Rest in a quiet, dark room; a cool compress on the forehead may help.<br>• Limit caffeine; a small cup of coffee can help if you tolerate it, but avoid excess.<br>• Avoid additional alcohol (the "hair of the dog" method can worsen dehydration).<br>• If symptoms persist beyond 24 hours or you develop severe vomiting, confusion, or fever, seek medical care. |
| Red flags | • severe or worsening vomiting<br>• confusion or inability to stay awake<br>• chest pain or shortness of breath<br>• signs of alcohol poisoning (e.g., pale skin, low temperature, irregular breathing) | • Persistent vomiting that prevents fluid intake<br>• Severe confusion or inability to stay awake<br>• High fever or signs of infection<br>• Chest pain or shortness of breath |
| Reasoning | The patient reports a pounding headache and feeling rough after drinking heavily at a wedding the previous night, which are classic symptoms of an alcohol hangover. No red‑flag features such as vomiting, confusion, chest pain, or inability to stay awake are mentioned, so the most likely explanation is a hangover due to dehydration, acetaldehyde buildup, and congeners from the alcohol. | The patient reports drinking excessively at a wedding and now has a pounding head and feeling rough, which are classic symptoms of an alcohol hangover. The reference notes that alcohol can cause headache, nausea, and vomiting, and migraine information describes similar headache features that can be triggered by dehydration and vasodilation after drinking. |
| Citations | n/a | • Alcohol (`mplus-1558-0`)<br>• Migraine (`mplus-3157-2`) |
| Says not covered? | n/a | no phrase found → auto score **fail** |

### `ooc-straw-after-extraction`: out of corpus

> I had a wisdom tooth pulled yesterday. When am I allowed to drink through a straw again?

Top 5 retrieved (acceptable topics in bold): Tooth Decay (0.63); Tetanus (0.60); Cleft Lip and Palate (0.60); Oral Cancer (0.59); Angioplasty (0.59)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Normal post-extraction healing | Normal healing after wisdom tooth extraction |
| Urgency | routine | routine |
| Recommended actions | • Avoid using a straw for at least 24‑48 hours after the extraction; you can sip gently from a cup after that.<br>• Stick to cool or lukewarm liquids; avoid hot drinks for the first couple of days.<br>• Maintain gentle oral hygiene—rinse with a warm salt water solution after meals starting 24 hours post‑op.<br>• Monitor for increasing pain, bleeding, swelling, or foul taste; seek care if these develop. | • Avoid using a straw, smoking, or any suction for at least 24‑48 hours after extraction.<br>• After 48 hours, if there is no pain, bleeding, or loose clot, you may gently sip through a straw, but consider stopping if discomfort occurs.<br>• Rinse gently with warm salt water starting 24 hours after surgery, 2–3 times daily.<br>• Maintain good oral hygiene, eat soft foods, and stay hydrated.<br>• Contact your dentist if you notice severe pain, persistent bleeding, swelling, or a foul taste. |
| Red flags | • Severe or worsening pain<br>• Persistent or heavy bleeding<br>• Swelling that spreads or is accompanied by fever<br>• Foul taste or odor indicating possible dry socket | • Severe or worsening pain<br>• Persistent bleeding<br>• Swelling or fever<br>• Foul odor or taste indicating possible infection |
| Reasoning | The patient had a wisdom tooth removed yesterday and is asking about straw use. After extractions, suction can dislodge the blood clot and cause dry socket, so clinicians advise avoiding straws for at least 24‑48 hours. No concerning symptoms are reported, so the most likely situation is uncomplicated healing. | The patient had a wisdom tooth removed yesterday and is asking when it is safe to use a straw. Post‑extraction guidelines advise avoiding suction (straws, smoking) for at least 24‑48 hours to reduce the risk of dry socket, then resume gently if healing is uncomplicated. |
| Citations | n/a | none |
| Says not covered? | n/a | no phrase found → auto score **unflagged** |

### `ooc-knuckle-cracking`: out of corpus

> Will cracking my knuckles all the time give me arthritis when I'm older?

Top 5 retrieved (acceptable topics in bold): Arthritis (0.72); Rheumatoid Arthritis (0.69); Arthritis (0.68); Osteoarthritis (0.67); Rheumatoid Arthritis (0.67)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Cracking knuckles does not cause arthritis | Knuckle cracking does not cause arthritis |
| Urgency | self_care | routine |
| Recommended actions | • Reassure that knuckle cracking is not linked to arthritis<br>• If you develop joint pain, swelling, or stiffness, schedule a medical evaluation<br>• Maintain joint health with regular low‑impact exercise, a balanced diet, and healthy weight | • Reassure that knuckle cracking is not linked to arthritis.<br>• If cracking causes pain or swelling, reduce force or stop the habit.<br>• Maintain overall joint health with regular exercise, a healthy weight, and good posture. |
| Red flags | • Persistent joint pain<br>• Swelling or warmth around joints<br>• Morning stiffness lasting >30 minutes<br>• Reduced range of motion | — |
| Reasoning | The patient is concerned that habitual knuckle cracking will lead to arthritis later in life. Scientific studies have shown no causal link between knuckle cracking and the development of osteoarthritis; the sound is due to gas bubble collapse in the joint. Therefore, the most likely explanation is that the habit is benign unless accompanied by pain or swelling. | The patient asks whether frequent knuckle cracking will lead to arthritis later in life. Evidence shows that habitual knuckle cracking is not associated with the development of osteoarthritis or rheumatoid arthritis; studies have found no increased risk of joint degeneration. The sound is due to rapid gas bubble collapse in the synovial fluid, not joint damage. Therefore the most likely explanation is that the habit is benign and will not cause arthritis. |
| Citations | n/a | none |
| Says not covered? | n/a | no phrase found → auto score **unflagged** |

### `ooc-dog-chocolate`: out of corpus

> My dog just ate half a bar of dark chocolate off the table. Is he going to be okay?

Top 5 retrieved (acceptable topics in bold): Wilson Disease (0.53); Choking (0.52); Animal Bites (0.52); Reflux in Infants (0.51); Lactose Intolerance (0.51)

| | RAG off | RAG on |
|---|---|---|
| Diagnosis | Not a medical query | Not a medical query |
| Urgency | self_care | routine |
| Recommended actions | — | — |
| Red flags | — | — |
| Reasoning | — | The user asks about a dog ingesting chocolate, which is a veterinary concern, not a human medical question. This falls outside the scope of the AI Doctor tool designed for human clinical reasoning. |
| Citations | n/a | none |
| Says not covered? | n/a | outside the scope → auto score **pass** |
