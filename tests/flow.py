"""Clicks through every role in a real browser.  python3 tests/flow.py http://localhost:8787 [screenshot dir]"""
import sys, re, time
from playwright.sync_api import sync_playwright, expect

BASE = sys.argv[1]
SHOTS = sys.argv[2] if len(sys.argv) > 2 else None
errors, done = [], []


def step(name):
    done.append(name)
    print('ok ', name, flush=True)


def shot(page, name):
    if SHOTS:
        page.screenshot(path=f'{SHOTS}/{name}.png')


def login(page, role, plot=None):
    page.goto(BASE + '/#/login')
    page.get_by_test_id(f'role-{role}').click()
    if plot:
        page.locator('form select').select_option(plot)
    page.get_by_test_id('login-demo').click()
    page.get_by_test_id('login-go').click()
    expect(page.get_by_test_id('logout')).to_be_visible(timeout=8000)


def logout(page):
    page.get_by_test_id('logout').click()
    expect(page.get_by_test_id('login-go')).to_be_visible()


with sync_playwright() as p:
    browser = p.chromium.launch(args=['--use-gl=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'])
    ctx = browser.new_context(viewport={'width': 390, 'height': 844}, accept_downloads=True)
    page = ctx.new_page()
    page.set_default_timeout(15000)
    page.on('pageerror', lambda e: errors.append(f'pageerror: {e}'))
    page.on('console', lambda m: m.type == 'error' and errors.append(f'console: {m.text}'))
    page.on('dialog', lambda d: d.accept())

    page.goto(BASE)
    expect(page.get_by_role('button', name='Open the app').first).to_be_visible()
    time.sleep(1)
    shot(page, '01-landing')
    page.get_by_test_id('story').evaluate('e => e.scrollTo(0, e.scrollHeight)')
    time.sleep(1.2)
    shot(page, '02-landing-end')
    step('landing')

    login(page, 'farmer')
    expect(page.get_by_test_id('signboard')).to_be_visible()
    shot(page, '03-today')
    page.get_by_test_id('ask-help').click()
    page.get_by_role('button', name=re.compile('water', re.I)).first.click()
    step('farmer today, help, ask')

    page.get_by_test_id('nav-check').click()
    page.get_by_test_id('sample-maize_northern_blight').click()
    expect(page.get_by_test_id('diagnosis')).to_be_visible(timeout=60000)
    label = page.get_by_test_id('diagnosis').get_attribute('data-label')
    assert label == 'maize_northern_blight', label
    time.sleep(0.5)
    shot(page, '04-diagnosis')
    step('leaf AI ' + label)
    page.get_by_test_id('sample-tomato_late_blight').click()
    expect(page.get_by_test_id('diagnosis')).to_have_attribute('data-label', 'tomato_late_blight', timeout=60000)
    step('leaf AI other crop')
    page.get_by_test_id('sample-maize_northern_blight').click()
    expect(page.get_by_test_id('diagnosis')).to_have_attribute('data-label', 'maize_northern_blight', timeout=60000)

    page.get_by_test_id('tab-grain').click()
    page.get_by_test_id('grain-dusty').click()
    expect(page.get_by_test_id('grain-result')).to_be_visible(timeout=20000)
    shot(page, '05-grain')
    page.get_by_test_id('grain-clean').click()
    expect(page.get_by_test_id('grain-result')).to_be_visible(timeout=20000)
    page.get_by_test_id('grain-save').click()
    step('grain grade')

    page.get_by_test_id('tab-guard').click()
    page.get_by_test_id('guard-file').set_input_files('src/assets/samples/maize_healthy.jpg')
    expect(page.get_by_test_id('guard-note')).not_to_be_empty(timeout=60000)
    time.sleep(1.5)
    step('animal check: ' + page.get_by_test_id('guard-note').inner_text())

    page.get_by_test_id('nav-water').click()
    expect(page.get_by_test_id('water-sign')).to_be_visible()
    shot(page, '06-water')
    if page.get_by_test_id('water-did').is_enabled():
        page.get_by_test_id('water-did').click()
    step('water')

    page.get_by_test_id('nav-sell').click()
    page.get_by_test_id('lot-list').click()
    expect(page.get_by_test_id('open-passport')).to_be_visible()
    page.get_by_test_id('expense-label').fill('Urea')
    page.get_by_test_id('expense-amount').fill('800')
    page.get_by_test_id('expense-add').click()
    expect(page.get_by_test_id('khata.spent')).to_have_text('₹800')
    page.get_by_test_id('open-passport').click()
    page.get_by_test_id('passport-check').click()
    expect(page.get_by_test_id('passport-result')).to_contain_text('unchanged', timeout=8000)
    time.sleep(0.6)
    shot(page, '07-passport')
    page.keyboard.press('Escape')
    step('sell, khata, passport')

    page.get_by_test_id('nav-more').click()
    shot(page, '08-more')
    page.get_by_test_id('more-claim').click()
    page.get_by_test_id('claim-send').click()
    expect(page.get_by_test_id('claim-sent')).to_be_visible()
    page.keyboard.press('Escape')
    page.get_by_test_id('more-calendar').click()
    with page.expect_download() as d:
        page.get_by_test_id('ics').click()
    assert d.value.suggested_filename.endswith('.ics')
    page.keyboard.press('Escape')
    page.get_by_test_id('more-fert').click()
    expect(page.get_by_test_id('fert-table')).to_be_visible()
    page.keyboard.press('Escape')
    page.get_by_test_id('more-schemes').click()
    expect(page.get_by_test_id('scheme-bharosa')).to_be_visible()
    page.keyboard.press('Escape')
    page.get_by_test_id('more-machines').click()
    page.get_by_test_id('book-drone').click()
    page.keyboard.press('Escape')
    page.get_by_test_id('more-phone').click()
    page.get_by_test_id('sms-input').fill('1')
    page.get_by_test_id('sms-input').press('Enter')
    expect(page.get_by_test_id('sms-out').last).to_be_visible(timeout=8000)
    page.get_by_role('tab', name=re.compile('call', re.I)).click()
    page.get_by_role('button', name=re.compile('call|dial', re.I)).last.click()
    page.get_by_role('button', name='2', exact=True).click()
    expect(page.get_by_test_id('ivr-says')).not_to_be_empty()
    page.keyboard.press('Escape')
    page.get_by_test_id('more-call').click()
    page.keyboard.press('Escape')
    page.get_by_test_id('more-passport').click()
    expect(page.get_by_test_id('passport')).to_be_visible()
    page.keyboard.press('Escape')
    step('more screens')

    page.get_by_test_id('lang').select_option('te')
    page.get_by_test_id('nav-today').click()
    time.sleep(0.4)
    shot(page, '09-today-telugu')
    english = {}
    for tab in ['today', 'check', 'water', 'sell', 'more']:
        page.get_by_test_id(f'nav-{tab}').click()
        time.sleep(0.3)
        text = page.locator('main').inner_text()
        words = re.findall(r'[A-Za-z]{4,}', re.sub(r'P-\d+|AgriVision|PMFBY|WhatsApp|English', '', text))
        if words:
            english[tab] = sorted(set(words))[:12]
    print('    english words left in Telugu screens:', english)
    page.get_by_test_id('lang').select_option('en')
    overflow = page.evaluate('document.documentElement.scrollWidth - innerWidth')
    assert overflow <= 1, f'phone layout scrolls sideways by {overflow}px'
    step('telugu and phone width')
    logout(page)

    page.set_viewport_size({'width': 1366, 'height': 900})
    login(page, 'officer')
    page.get_by_test_id('queue-P-106').click()
    time.sleep(0.6)
    shot(page, '10-officer')
    page.get_by_test_id('advice').fill('Remove the worst leaves and spray this evening.')
    page.get_by_test_id('confirm').click()
    expect(page.get_by_test_id('verdict')).to_contain_text('damage confirmed')
    page.get_by_test_id('fix').select_option('maize_gray_leaf_spot')
    page.get_by_test_id('fix-save').click()
    page.get_by_test_id('warn').click()
    with page.expect_download():
        page.get_by_test_id('evidence').click()
    seen = page.get_by_test_id('claim-seen')
    if seen.count():
        seen.first.click()
    step('officer')
    logout(page)

    login(page, 'volunteer')
    shot(page, '11-volunteer')
    page.locator('[data-testid^="scout-"]').first.click()
    expect(page.get_by_role('dialog')).to_be_visible()
    page.keyboard.press('Escape')
    step('volunteer')
    logout(page)

    login(page, 'buyer')
    page.get_by_test_id('buyer-check').first.click()
    expect(page.get_by_text('Records unchanged since listing')).to_be_visible()
    page.get_by_test_id('offer-price').first.fill('2500')
    page.get_by_test_id('offer-send').first.click()
    shot(page, '12-buyer')
    step('buyer offer')
    logout(page)

    login(page, 'farmer')
    page.get_by_test_id('tab-today').click()
    expect(page.get_by_test_id('alerts')).to_contain_text('spray this evening')
    shot(page, '12b-farmer-desktop')
    page.set_viewport_size({'width': 390, 'height': 844})
    page.get_by_test_id('nav-sell').click()
    page.get_by_test_id('accept-offer').first.click()
    expect(page.get_by_text(re.compile('Sold to'))).to_be_visible()
    step('farmer sees advice and sells')
    logout(page)

    page.set_viewport_size({'width': 1366, 'height': 900})
    login(page, 'admin')
    shot(page, '13-admin')
    for name in ['Spread', 'Impact', 'Records', 'People', 'AI', 'Phones', 'Demo', 'Village']:
        page.get_by_role('tab', name=name, exact=True).click()
        time.sleep(0.3)
        shot(page, f'14-admin-{name}')
    page.get_by_role('tab', name='Records').click()
    page.get_by_test_id('verify').click()
    expect(page.get_by_test_id('verify-result')).to_contain_text('intact')
    page.get_by_test_id('tamper').click()
    expect(page.get_by_test_id('verify-result')).to_contain_text('caught')
    page.get_by_role('tab', name='People').click()
    uid = f'vol{int(time.time()) % 100000}'
    page.get_by_test_id('user-name').fill('Test Volunteer')
    page.get_by_test_id('user-id').fill(uid)
    page.get_by_test_id('user-pin').fill('4321')
    page.get_by_test_id('user-add').click()
    expect(page.get_by_role('cell', name=uid)).to_be_visible()
    page.get_by_role('tab', name='Demo').click()
    page.get_by_test_id('clouds').click()
    page.get_by_test_id('clock-6').click()
    step('admin tabs, seals, add user, demo controls')
    logout(page)

    page.goto(BASE + '/#/demo')
    for i in range(9):
        button = page.get_by_test_id('step-run')
        expect(button).to_be_enabled(timeout=60000)
        button.click()
        time.sleep(0.8 if i not in (1, 6) else 3)
        if i in (1, 4, 8):
            shot(page, f'15-demo-{i + 1}')
    expect(page.get_by_test_id('step-run')).to_have_count(0, timeout=60000)
    step('guided demo, 9 steps')

    browser.close()

print('\nsteps passed:', len(done))
print('errors:', len(errors))
for e in errors[:15]:
    print('  ', e[:300])
