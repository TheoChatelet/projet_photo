/*
 * Banc photogrammétrie : rotation NEMA17 (A4988, micro-pas 1/16)
 * + capture Arducam Mega + sauvegarde SD (avec nouvelle tentative si échec)
 *
 * Version multi-tours : un tour complet par position de l'objet.
 * Entre deux tours, le programme s'arrête pour qu'on repositionne l'objet
 * (couché sur le côté, retourné...) afin de photographier toutes ses faces.
 * La carte SD n'est vidée qu'une seule fois, au démarrage : les photos de
 * tous les tours sont conservées (T1_001.JPG ... T1_024.JPG, T2_001.JPG ...).
 *
 * Câblage :
 *   EN    -> D8        STEP -> D11
 *   RST   -> D9         DIR -> D12
 *   SLEEP -> D10
 *   MS1/MS2/MS3 -> 5V (micro-pas 1/16)
 *   VDD/GND  -> 5V/GND Arduino
 *   VMOT/GND -> alim 24V (+ condensateur 100µF)
 *   Arducam Mega   CS -> D53
 *   Module microSD CS (SS) -> D49
 *   (MISO 50 / MOSI 51 / SCK 52 partagés, bus SPI matériel du Mega)
 *   Bouton "continuer" (optionnel) : entre D2 et GND
 *   Sans bouton : taper une lettre puis Entrée dans le moniteur série
 */

#include <SPI.h>
#include <SD.h>
#include <Arducam_Mega.h>

const int enPin = 8;
const int rstPin = 9;
const int slpPin = 10;
const int stepPin = 11;
const int dirPin = 12;
const int boutonPin = 2;

const int camCsPin = 53;
const int sdCsPin = 49;

const long pasParTour = 3200;                    // 200 x 16 : micro-pas 1/16 (Moons 17HD1008, 1.8°/pas)
const int nbPhotosParTour = 30;                  // 30 photos = une tous les 12°
const int nbTours = 2;                           // un tour par position de l'objet (2 ou 3)
const unsigned long pauseAvantPhoto = 2500;      // ms, laisse le temps aux vibrations de s'arrêter
const unsigned long delaiAvantReprise = 3000;    // ms, le temps de retirer la main du champ

Arducam_Mega camera(camCsPin);

// Prototypes (l'IDE Arduino les génère tout seul, mais les écrire rend le code
// compilable aussi hors de l'IDE)
void attendreRepositionnement(int tour);
void viderCarteSD();
void photoDeChauffe();
void avancer(long pas);
void capturerEtSauvegarder(int tour, int numero);

void setup() {
  Serial.begin(115200);

  pinMode(enPin, OUTPUT);
  pinMode(rstPin, OUTPUT);
  pinMode(slpPin, OUTPUT);
  pinMode(stepPin, OUTPUT);
  pinMode(dirPin, OUTPUT);
  pinMode(boutonPin, INPUT_PULLUP);

  digitalWrite(enPin, LOW);   // EN actif à l'état bas : LOW = driver activé
  digitalWrite(rstPin, HIGH); // RST actif à l'état bas : HIGH = pas en reset
  digitalWrite(slpPin, HIGH); // SLEEP actif à l'état bas : HIGH = éveillé
  digitalWrite(dirPin, HIGH); // sens de rotation (inverse HIGH/LOW si besoin)

  pinMode(camCsPin, OUTPUT);
  pinMode(sdCsPin, OUTPUT);
  digitalWrite(camCsPin, HIGH);
  digitalWrite(sdCsPin, HIGH);

  // SD avant la caméra : l'ordre inverse provoque un conflit sur le bus SPI partagé
  if (!SD.begin(sdCsPin)) {
    Serial.println("Erreur : carte SD introuvable.");
    while (true);
  }

  viderCarteSD();   // une seule fois : les tours suivants s'ajoutent sur la carte

  camera.begin();
  photoDeChauffe();

  for (int tour = 1; tour <= nbTours; tour++) {
    if (tour > 1) {
      attendreRepositionnement(tour);
    }

    Serial.print("=== Tour ");
    Serial.print(tour);
    Serial.print("/");
    Serial.print(nbTours);
    Serial.println(" ===");

    long position = 0;  // en micro-pas depuis le début du tour
    for (int i = 1; i <= nbPhotosParTour; i++) {
      // Position cible absolue, arrondie : pas d'erreur cumulée
      // (24 x 133 = 3192 micro-pas au lieu de 3200 avec un pas fixe arrondi)
      long cible = (2L * i * pasParTour + nbPhotosParTour) / (2L * nbPhotosParTour);
      avancer(cible - position);
      position = cible;

      delay(pauseAvantPhoto);
      capturerEtSauvegarder(tour, i);
    }
  }

  digitalWrite(enPin, HIGH);  // coupe le courant moteur à la fin
  Serial.println("Sequence terminee.");
}

void loop() {
  // rien : toute la séquence se joue une fois dans setup()
}

void attendreRepositionnement(int tour) {
  digitalWrite(enPin, HIGH);  // moteur non alimenté pendant l'attente (moins de chauffe)

  Serial.println();
  Serial.print("Tour ");
  Serial.print(tour - 1);
  Serial.println(" termine.");
  Serial.println("Repositionnez l'objet (couche sur le cote, retourne...),");
  Serial.println("puis appuyez sur le bouton ou envoyez une lettre dans le moniteur serie.");

  while (Serial.available()) Serial.read();  // ignore ce qui a été envoyé avant

  while (true) {
    if (Serial.available()) {
      while (Serial.available()) Serial.read();
      break;
    }
    if (digitalRead(boutonPin) == LOW) {
      delay(50);  // anti-rebond
      if (digitalRead(boutonPin) == LOW) break;
    }
  }

  Serial.println("Reprise dans 3 s...");
  delay(delaiAvantReprise);
  digitalWrite(enPin, LOW);   // réactive le moteur
  delay(200);
}

void viderCarteSD() {
  Serial.println("Nettoyage de la carte SD...");
  int supprimes = 0;
  File racine = SD.open("/");
  while (true) {
    File entree = racine.openNextFile();
    if (!entree) {
      break;
    }
    String nom = entree.name();
    bool estDossier = entree.isDirectory();
    entree.close();
    if (!estDossier) {
      SD.remove(nom);
      supprimes++;
    }
  }
  racine.close();
  Serial.print(supprimes);
  Serial.println(" fichier(s) supprime(s).");
}

void photoDeChauffe() {
  // Première image jetée : le temps que la balance des blancs se stabilise
  camera.takePicture(CAM_IMAGE_MODE_UXGA, CAM_IMAGE_PIX_FMT_JPG);
  while (camera.getReceivedLength() > 0) {
    camera.readByte();
  }
  delay(500);
}

void avancer(long pas) {
  for (long i = 0; i < pas; i++) {
    digitalWrite(stepPin, HIGH);
    delayMicroseconds(800);
    digitalWrite(stepPin, LOW);
    delayMicroseconds(800);
  }
}

void capturerEtSauvegarder(int tour, int numero) {
  char nomFichier[13];
  sprintf(nomFichier, "T%d_%03d.JPG", tour, numero);  // format 8.3 : T1_001.JPG

  const int maxEssais = 3;
  bool succes = false;

  for (int essai = 1; essai <= maxEssais && !succes; essai++) {
    if (essai > 1) {
      Serial.print("Nouvelle tentative (");
      Serial.print(essai);
      Serial.print("/");
      Serial.print(maxEssais);
      Serial.println(") sans bouger le moteur...");
    }

    camera.takePicture(CAM_IMAGE_MODE_UXGA, CAM_IMAGE_PIX_FMT_JPG);

    File fichier = SD.open(nomFichier, FILE_WRITE);
    if (!fichier) {
      Serial.print("Erreur ouverture fichier : ");
      Serial.println(nomFichier);
      continue;
    }

    bool enImage = false;
    uint8_t octetPrecedent = 0;

    while (camera.getReceivedLength() > 0) {
      uint8_t octet = camera.readByte();

      if (!enImage && octetPrecedent == 0xFF && octet == 0xD8) {
        enImage = true;
        fichier.write((uint8_t)0xFF);
      }

      if (enImage) {
        fichier.write(octet);
        if (octetPrecedent == 0xFF && octet == 0xD9) {
          succes = true;
          break;
        }
      }

      octetPrecedent = octet;
    }

    fichier.close();

    if (!succes) {
      SD.remove(nomFichier);
    }
  }

  if (succes) {
    Serial.print("Photo enregistree : ");
    Serial.println(nomFichier);
  } else {
    Serial.print("Echec apres ");
    Serial.print(maxEssais);
    Serial.print(" tentatives : ");
    Serial.println(nomFichier);
  }
}
