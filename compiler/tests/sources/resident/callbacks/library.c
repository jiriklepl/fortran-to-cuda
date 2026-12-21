static void (*saved)(void);

void save_callback(void (*p)(void)) {
    saved = p;
    saved();
}

void finish(void) {
    saved();
}
